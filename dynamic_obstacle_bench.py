"""
Benchmark "obstaculo no caminho": o agente consegue replanejar?

Para cada par (start, goal) cujo caminho otimo tem celula interna, coloca um
obstaculo FIXO (pinned, nao decai) no meio do caminho otimo, desde que exista
desvio. O agente parte do start com o goal mantido, que e exatamente a
semantica de "o estado atual vira novo inicio" do viewer.

Mede sucesso e razao passos / otimo-com-obstaculo. Obstaculos transientes
estocasticos ficam DESLIGADOS (p_base = 0) para isolar o efeito do bloqueio.

--escape: em vez de rodar a politica gulosa ate o limite, detecta ciclo
(repeticao do par celula + observacao) e, no lugar de parar, toma a melhor
acao ainda nao tentada naquele par, entre as que o sensor pa mostra livres.
Como tudo e deterministico, uma unica rodada com escapes ilimitados da o
resultado exato para qualquer orcamento K de escapes: o episodio com
orcamento K e identico ao ilimitado ate o (K+1)-esimo escape. Mede quanto
das falhas e so um empate local do Q.

--ladder: escada de estrategias de execucao, cada nivel so atua nos pares
que o anterior nao resolveu (sucesso acumulado por nivel):
    L0 gulosa
    L1 + escape de ciclo (melhor acao ainda nao tentada na celula)
    L2 + 1 reinicio na posicao atual, ESQUECENDO o mapa (estrategia antiga)
    L2m+ 1 reinicio na posicao atual, MANTENDO as marcas do mapa
    L3 + ate N tentativas estocasticas (softmax de Q), mantendo as marcas
    L4 + BFS no fim (referencia: resolve todo par alcancavel por construcao)
L2 e L2m sao alternativas (as duas partem de L1); L3 parte de L2m.

USO:
    python dynamic_obstacle_bench.py -d <run_dir> [<run_dir> ...]
    python dynamic_obstacle_bench.py -d <run_dir> --max-pairs 600 --model model_last.pth
    python dynamic_obstacle_bench.py -d <run_dir> --escape
    python dynamic_obstacle_bench.py -d <run_dir> --ladder [--stoch-temp 0.5 --stoch-restarts 3]
"""
import argparse
from typing import Optional, Tuple

import numpy as np
import torch

from dynamic_maze_start_goal import load_trained_run, all_valid_pairs, MazeTopology
from transient_obstacles     import TransientObstacleManager, TransientConfig

NO_RANDOM = TransientConfig(p_base=0.0, p_max=0.0, crowding=1.0, decay=0.0)


def attach_pinned_only(env) -> None:
    """Garante um gerenciador sem colocacao aleatoria: so obstaculos fixos.

    Modelos treinados sem --transient nao tem gerenciador; os treinados com
    ele trocam a configuracao por NO_RANDOM (as marcas do map feature, se
    houver, continuam funcionando porque leem env.transient.active).
    """
    if env.transient is None:
        env.transient = TransientObstacleManager(env.topo.walkable, NO_RANDOM)
    else:
        env.transient.cfg = NO_RANDOM


def bfs_blocked(topo: MazeTopology, src: int, blocked: np.ndarray) -> np.ndarray:
    """Distancias a partir de src ignorando as celulas `blocked`."""
    dist = np.full(topo.n, -1, dtype=np.int32)
    if blocked[src]:
        return dist
    dist[src], frontier, d = 0, [src], 0
    while frontier:
        d += 1
        nxt = []
        for u in frontier:
            for v in topo.nbr[u]:
                if v >= 0 and not blocked[v] and dist[v] < 0:
                    dist[v] = d
                    nxt.append(int(v))
        frontier = nxt
    return dist


def optimal_path(topo: MazeTopology, s: int, g: int):
    d, path, cur = topo.dist[:, g], [s], s
    while cur != g:
        cur = next(int(v) for v in topo.nbr[cur] if v >= 0 and d[v] == d[cur] - 1)
        path.append(cur)
    return path


ESCAPE_BUDGETS = (0, 1, 2, 4, 8, None)          # None = ilimitado

# Estrategia de escape completa (a mesma do viewer, tecla E): escape de ciclo;
# se a tentativa falhar, a posicao atual vira o novo start (goal mantido) e o
# agente tenta de novo, ate este numero de vezes. Depois disso: falha.
ESCAPE_AUTO_RESTARTS = 1

# O que o escape exclui num ciclo:
#   "cell": toda acao ja tomada NESTA CELULA na tentativa atual, com qualquer
#           observacao. Se o agente voltou a celula depois de tomar a acao, ela
#           leva a um ciclo (a regra pedida para a estrategia do viewer).
#   "obs":  so as acoes ja tomadas neste mesmo par (celula, observacao). Com o
#           mapa memory a observacao muda depois que o obstaculo e visto, e a
#           acao que levou ao ciclo antes da marca pode ser repetida.
ESCAPE_SCOPE = "cell"
ESCAPE_SCOPES = ("cell", "obs")

# Reinicio da estrategia de escape: manter as marcas do mapa de obstaculos
# (o agente ja sabe onde o obstaculo esta). Sem isso o reinicio repete a
# tentativa anterior (medido: 0 de 5.343 episodios salvos).
ESCAPE_RESTART_KEEP_MARKS = True

# Tentativas estocasticas depois do reinicio deterministico: amostra a acao de
# softmax(Q normalizado / STOCH_TEMP) entre as livres no sensor pa. Q e
# normalizado pela amplitude do estado ((q - max) / (max - min)), entao a
# temperatura nao depende da escala do Q de cada modelo.
# Medido no modelo rank1_100k_more_new_layer_lr/457 (1.781 pares):
#   T 0.25 / 0.5 / 1.0 com 3 tentativas -> 90,6 / 92,5 / 94,4 %
#   T 1.0 / 2.0 com 6 tentativas         -> 96,9 / 97,4 % (passos/otimo 2,66 / 2,99)
STOCH_TEMP     = 1.0
STOCH_RESTARTS = 6


@torch.no_grad()
def _q_values(agent, state) -> np.ndarray:
    out = agent.policy_net(state)
    q = out[0] if isinstance(out, tuple) else out
    return q[0].float().cpu().numpy()


@torch.no_grad()
def escape_action(env, agent, state, tried: dict,
                  scope: str = ESCAPE_SCOPE) -> Tuple[Optional[int], bool]:
    """Acao da politica gulosa com escape de ciclo, no estado atual do env.

    `tried` e a memoria da tentativa, atualizada aqui: guarda as acoes ja
    tomadas em cada par (celula, observacao) e em cada celula. Na 1a visita
    ao par: argmax Q. Num par repetido (ciclo): a acao de maior Q, entre as
    livres no sensor pa (o que o agente ja enxerga), que ainda nao foi tomada
    -- na celula inteira (scope="cell") ou so neste par (scope="obs"). Cada
    novo escape no mesmo estado desce um degrau no ranking de Q: melhor, 2a
    melhor, 3a melhor... Devolve (acao, foi_escape); acao None = nenhuma acao
    livre sobrou (o episodio falha com SEM_ACAO).
    """
    if scope not in ESCAPE_SCOPES:
        raise ValueError(f"scope={scope!r}: use um de {ESCAPE_SCOPES}")
    cur  = int(env.cur_idx)
    key  = (cur, state.cpu().numpy().tobytes())
    done_here = tried.setdefault(key, [])
    at_cell   = tried.setdefault(("cell", cur), [])
    q = _q_values(agent, state)
    if done_here:                                # par repetido: ciclo
        used  = at_cell if scope == "cell" else done_here
        free  = env._pa_row(cur) > 0
        order = [int(a) for a in np.argsort(-q) if free[a] and a not in used]
        if not order:
            return None, True
        a, escaped = order[0], True
    else:
        a, escaped = int(np.argmax(q)), False
    done_here.append(a)
    at_cell.append(a)
    return a, escaped


def reset_keep_marks(env, start: int, goal: int,
                     marks: Optional[np.ndarray] = None) -> torch.Tensor:
    """env.reset(start, goal) preservando as marcas do mapa de obstaculos.

    O reset normal apaga o mapa (memoria do episodio). Num reinicio da
    estrategia de escape o agente continua sendo o mesmo e ja viu os
    obstaculos: as marcas antigas voltam e a observacao e reescrita com elas.
    Sem mapa (modelo sem map feature) e um reset comum.
    """
    state = env.reset(start, goal)
    if marks is None or env._t_map is None or not marks.any():
        return state
    env._t_mark |= marks
    env._t_mark[env.cur_idx] = False             # o agente esta ali: livre
    env._obs[:] = 0.0
    env._write_prefix(env._obs, env.cur_idx)
    env.write_goal_slice(env._obs, env.cur_idx, env.goal_idx)
    return env._tensor()


def current_marks(env) -> Optional[np.ndarray]:
    return env._t_mark.copy() if env._t_map is not None else None


@torch.no_grad()
def rollout_escape(env, agent, start: int, goal: int, max_steps: int,
                   scope: str = ESCAPE_SCOPE, marks: Optional[np.ndarray] = None):
    """Gulosa com escape de ciclo. Devolve (sucesso, passos, escapes usados,
    motivo): motivo e "GOAL", "SEM_ACAO" (todas as acoes livres ja tentadas
    num par repetido) ou "LIMITE".

    O ciclo e a repeticao de (celula, observacao). Nesse caso a acao e a de
    maior Q ainda nao tentada naquele par, so entre as livres no sensor pa
    (informacao que o agente ja tem). Sem acao livre nao tentada: falha.
    `marks`: marcas do mapa a preservar no reset (reinicio que lembra).
    """
    state = reset_keep_marks(env, start, goal, marks)
    tried: dict = {}
    escapes = 0
    for t in range(1, max_steps + 1):
        a, escaped = escape_action(env, agent, state, tried, scope)
        if a is None:
            return False, t - 1, escapes, "SEM_ACAO"
        escapes += int(escaped)
        state, _, done, _ = env.step(a)
        if done:
            return True, t, escapes, "GOAL"
    return False, max_steps, escapes, "LIMITE"


def sample_action(env, agent, state, rng: np.random.Generator,
                  temp: float = STOCH_TEMP) -> Optional[int]:
    """Acao amostrada de softmax(Q normalizado / temp), so entre as livres."""
    q    = _q_values(agent, state)
    free = env._pa_row(int(env.cur_idx)) > 0
    if not free.any():
        return None
    z = (q - q.max()) / max(float(q.max() - q.min()), 1e-8)    # em [-1, 0]
    logits = np.where(free, z / max(temp, 1e-6), -np.inf)
    p = np.exp(logits - logits[free].max())
    p /= p.sum()
    return int(rng.choice(len(p), p=p))


@torch.no_grad()
def rollout_sample(env, agent, start: int, goal: int, max_steps: int,
                   rng: np.random.Generator, temp: float = STOCH_TEMP,
                   marks: Optional[np.ndarray] = None):
    """Tentativa estocastica (sem deteccao de ciclo: o acaso quebra ciclos).
    Devolve (sucesso, passos)."""
    state = reset_keep_marks(env, start, goal, marks)
    for t in range(1, max_steps + 1):
        a = sample_action(env, agent, state, rng, temp)
        if a is None:
            return False, t - 1
        state, _, done, _ = env.step(a)
        if done:
            return True, t
    return False, max_steps


@torch.no_grad()
def rollout_escape_restart(env, agent, start: int, goal: int, max_steps: int,
                           restarts: int = ESCAPE_AUTO_RESTARTS,
                           scope: str = ESCAPE_SCOPE):
    """rollout_escape + reinicio na posicao atual quando a tentativa falha.

    Cada tentativa tem `max_steps` proprios. O reinicio passa pelo env.reset:
    os obstaculos fixos ficam, mas as marcas do mapa e a memoria de acoes
    tentadas recomecam. Devolve (sucesso, passos totais, escapes, motivo,
    reinicios usados).
    """
    total_steps = total_esc = 0
    cur = start
    for k in range(restarts + 1):
        ok, t, esc, why = rollout_escape(env, agent, cur, goal, max_steps, scope)
        total_steps += t
        total_esc   += esc
        if ok:
            return True, total_steps, total_esc, why, k
        cur = int(env.cur_idx)
    return False, total_steps, total_esc, why, restarts


@torch.no_grad()
def bench_escape(run_dir: str, model_name: str, max_pairs: Optional[int], seed: int,
                 scope: str = ESCAPE_SCOPE):
    """Como bench(), mas com rollout_escape: sucesso por orcamento de escapes."""
    _, topo, env, agent, s, _ = load_trained_run(run_dir, model_name,
                                                 transient=True, device="cuda"
                                                 if torch.cuda.is_available() else "cpu")
    attach_pinned_only(env)
    agent.policy_net.eval()
    pairs = all_valid_pairs(topo)
    pairs = pairs[topo.dist[pairs[:, 0], pairs[:, 1]] >= 2]
    if max_pairs and len(pairs) > max_pairs:
        pairs = pairs[np.sort(np.random.default_rng(seed).choice(len(pairs), max_pairs,
                                                                 replace=False))]
    max_steps = int(s["max_steps"])
    blocked   = np.zeros(topo.n, dtype=bool)
    res = []                                     # (sucesso, passos/otimo, escapes)
    for st, g in pairs:
        st, g = int(st), int(g)
        path = optimal_path(topo, st, g)
        ob   = path[len(path) // 2]
        blocked[:] = False
        blocked[ob] = True
        d_new = bfs_blocked(topo, g, blocked)[st]
        if d_new <= 0:
            continue
        env.transient.pinned[:] = False
        env.transient.pin(ob)
        ok, t, esc, why = rollout_escape(env, agent, st, g, max_steps, scope)
        ok2, t2, _, _, k2 = rollout_escape_restart(env, agent, st, g, max_steps,
                                                   scope=scope)
        env.transient.unpin(ob)
        res.append((ok, t / d_new, esc, why, ok2, t2 / d_new, k2))
    n = max(1, len(res))
    rows = []
    for k in ESCAPE_BUDGETS:
        sel = [r for r in res if r[0] and (k is None or r[2] <= k)]
        rows.append((k, 100.0 * len(sel) / n,
                     float(np.mean([r[1] for r in sel])) if sel else float("nan")))
    fails = {w: sum(1 for r in res if r[3] == w) for w in ("SEM_ACAO", "LIMITE")}
    full  = [r for r in res if r[4]]
    restart = (100.0 * len(full) / n,
               float(np.mean([r[5] for r in full])) if full else float("nan"),
               sum(1 for r in full if r[6] > 0))
    return len(res), rows, fails, restart


LADDER = ("L0 gulosa", "L1 + escape", "L2 + reinicio esquecendo o mapa",
          "L2m + reinicio mantendo o mapa", "L3 + estocastico", "L4 + BFS")


@torch.no_grad()
def bench_ladder(run_dir: str, model_name: str, max_pairs: Optional[int],
                 seed: int, scope: str = ESCAPE_SCOPE, temp: float = STOCH_TEMP,
                 stoch_restarts: int = STOCH_RESTARTS):
    """Escada de estrategias de execucao (ver --ladder no docstring).

    Devolve (n_pares, linhas); cada linha e (nome, sucesso %, passos/otimo dos
    sucessos, salvos por este nivel, sucesso % com passos <= 2x o otimo,
    idem <= 3x). Passos/otimo soma os passos de todas as tentativas ate o
    sucesso. As colunas com orcamento separam replanejamento eficiente de
    busca por forca bruta: num maze de 45 celulas, varias tentativas longas
    acham o goal ate andando ao acaso (ver --stoch-temp 1e6, acao uniforme). O estocastico usa um RNG por par
    (seed, start, goal): reprodutivel e independente da ordem.
    """
    _, topo, env, agent, s, _ = load_trained_run(run_dir, model_name,
                                                 transient=True, device="cuda"
                                                 if torch.cuda.is_available() else "cpu")
    attach_pinned_only(env)
    agent.policy_net.eval()
    pairs = all_valid_pairs(topo)
    pairs = pairs[topo.dist[pairs[:, 0], pairs[:, 1]] >= 2]
    if max_pairs and len(pairs) > max_pairs:
        pairs = pairs[np.sort(np.random.default_rng(seed).choice(len(pairs), max_pairs,
                                                                 replace=False))]
    max_steps = int(s["max_steps"])
    blocked   = np.zeros(topo.n, dtype=bool)
    keys = ["L0", "L1", "L2", "L2m"] + [f"L3_{k}" for k in range(1, stoch_restarts + 1)] + ["L4"]
    solved = {k: [] for k in keys}               # passos/otimo de cada sucesso
    n = 0
    for st, g in pairs:
        st, g = int(st), int(g)
        path = optimal_path(topo, st, g)
        ob   = path[len(path) // 2]
        blocked[:] = False
        blocked[ob] = True
        d_new = bfs_blocked(topo, g, blocked)[st]
        if d_new <= 0:
            continue
        n += 1
        env.transient.pinned[:] = False
        env.transient.pin(ob)

        # L0 / L1: uma rodada com escape ilimitado (L0 = sucesso sem escape)
        ok, t, esc, _ = rollout_escape(env, agent, st, g, max_steps, scope)
        if ok and esc == 0:
            solved["L0"].append(t / d_new)
        if ok:
            for k in keys[1:]:
                solved[k].append(t / d_new)
            env.transient.unpin(ob)
            continue
        cur, marks, steps = int(env.cur_idx), current_marks(env), t

        # L2: reinicio esquecendo o mapa (alternativa, nao encadeia)
        ok2, t2, _, _ = rollout_escape(env, agent, cur, g, max_steps, scope)
        if ok2:
            solved["L2"].append((steps + t2) / d_new)

        # L2m: reinicio mantendo o mapa
        ok, t, _, _ = rollout_escape(env, agent, cur, g, max_steps, scope, marks)
        steps += t
        if ok:
            for k in keys[3:]:
                solved[k].append(steps / d_new)
            env.transient.unpin(ob)
            continue

        # L3: tentativas estocasticas, cada uma da posicao atual, com o mapa
        rng = np.random.default_rng([seed, st, g])
        done_k = None
        for k in range(1, stoch_restarts + 1):
            cur, marks = int(env.cur_idx), current_marks(env)
            ok, t = rollout_sample(env, agent, cur, g, max_steps, rng, temp, marks)
            steps += t
            if ok:
                done_k = k
                break
        if done_k is not None:
            for k in range(done_k, stoch_restarts + 1):
                solved[f"L3_{k}"].append(steps / d_new)
            solved["L4"].append(steps / d_new)
            env.transient.unpin(ob)
            continue

        # L4: BFS da posicao final (referencia)
        dist = bfs_blocked(topo, g, env.transient.active)
        cur  = int(env.cur_idx)
        if dist[cur] >= 0:
            solved["L4"].append((steps + int(dist[cur])) / d_new)
        env.transient.unpin(ob)

    n = max(1, n)
    names = {"L0": LADDER[0], "L1": LADDER[1], "L2": LADDER[2], "L2m": LADDER[3],
             "L4": LADDER[5]}
    rows, prev = [], 0
    for k in keys:
        name = names.get(k) or f"{LADDER[4]} ({k.split('_')[1]} tentativa"
        if k.startswith("L3"):
            name += "s)" if k.split('_')[1] != "1" else ")"
        cnt = len(solved[k])
        base = len(solved["L1"]) if k in ("L2", "L2m") else prev
        r = np.asarray(solved[k], dtype=float)
        rows.append((name, 100.0 * cnt / n,
                     float(r.mean()) if cnt else float("nan"),
                     cnt - base,
                     100.0 * float((r <= 2.0).sum()) / n,
                     100.0 * float((r <= 3.0).sum()) / n))
        if k != "L2":                           # L2 e alternativa, nao encadeia
            prev = cnt
    return n, rows


@torch.no_grad()
def bench(run_dir: str, model_name: str, max_pairs: Optional[int], seed: int):
    _, topo, env, agent, s, _ = load_trained_run(run_dir, model_name,
                                                 transient=True, device="cuda"
                                                 if torch.cuda.is_available() else "cpu")
    attach_pinned_only(env)
    pairs = all_valid_pairs(topo)
    pairs = pairs[topo.dist[pairs[:, 0], pairs[:, 1]] >= 2]
    if max_pairs and len(pairs) > max_pairs:
        pairs = pairs[np.sort(np.random.default_rng(seed).choice(len(pairs), max_pairs,
                                                                 replace=False))]
    max_steps = int(s["max_steps"])
    blocked   = np.zeros(topo.n, dtype=bool)
    n = ok = 0
    ratios = []
    for st, g in pairs:
        st, g = int(st), int(g)
        path = optimal_path(topo, st, g)
        ob   = path[len(path) // 2]
        blocked[:] = False
        blocked[ob] = True
        d_new = bfs_blocked(topo, g, blocked)[st]
        if d_new <= 0:
            continue                             # sem desvio possivel
        n += 1
        env.transient.pinned[:] = False
        env.transient.pin(ob)
        state = env.reset(st, g)
        for t in range(1, max_steps + 1):
            state, _, done, _ = env.step(agent.act(state, eval=True))
            if done:
                ok += 1
                ratios.append(t / d_new)
                break
        env.transient.unpin(ob)
    return n, 100.0 * ok / max(1, n), float(np.mean(ratios)) if ratios else float("nan"), s


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-d", "--dirs", nargs="+", required=True)
    p.add_argument("--model", dest="model_name", default="model_best.pth")
    p.add_argument("--max-pairs", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--escape-scope", choices=ESCAPE_SCOPES, default=ESCAPE_SCOPE,
                   help="o que o escape exclui num ciclo: acoes ja tomadas na "
                        "celula ('cell') ou so no par celula+observacao ('obs') "
                        "(default: %(default)s)")
    p.add_argument("--escape", action="store_true",
                   help="escape de ciclo pela melhor acao nao tentada; "
                        "imprime o sucesso por orcamento de escapes")
    p.add_argument("--ladder", action="store_true",
                   help="escada de estrategias de execucao (L0..L4)")
    p.add_argument("--stoch-temp", type=float, default=STOCH_TEMP,
                   help="[ladder] temperatura do softmax (default: %(default)s)")
    p.add_argument("--stoch-restarts", type=int, default=STOCH_RESTARTS,
                   help="[ladder] tentativas estocasticas (default: %(default)s)")
    args = p.parse_args()

    if args.ladder:
        for d in args.dirs:
            n, rows = bench_ladder(d, args.model_name, args.max_pairs, args.seed,
                                   args.escape_scope, args.stoch_temp,
                                   args.stoch_restarts)
            print(f"{d}  ({args.model_name}, {n} pares, escape {args.escape_scope}, "
                  f"T {args.stoch_temp})")
            for name, sr, ratio, saved, b2, b3 in rows:
                print(f"    {name:<46} sucesso {sr:6.2f}%  passos/otimo "
                      f"{ratio:6.3f}  (+{saved:<4d})  <=2x {b2:6.2f}%  <=3x {b3:6.2f}%")
        return

    if args.escape:
        for d in args.dirs:
            n, rows, fails, restart = bench_escape(d, args.model_name,
                                                   args.max_pairs, args.seed,
                                                   args.escape_scope)
            print(f"{d}  ({args.model_name}, {n} pares, escape scope "
                  f"{args.escape_scope})")
            for k, sr, ratio in rows:
                lbl = "ilimitado" if k is None else str(k)
                print(f"    escapes <= {lbl:<9} sucesso {sr:6.2f}%  passos/otimo {ratio:.3f}")
            print(f"    falhas com escape ilimitado: sem acao nova {fails['SEM_ACAO']}, "
                  f"limite de passos {fails['LIMITE']}")
            print(f"    escape + {ESCAPE_AUTO_RESTARTS} reinicio na posicao atual "
                  f"(viewer, tecla E): sucesso {restart[0]:6.2f}%  passos/otimo "
                  f"{restart[1]:.3f}  ({restart[2]} sucessos so apos reiniciar)")
        return

    for d in args.dirs:
        n, sr, ratio, s = bench(d, args.model_name, args.max_pairs, args.seed)
        feat = (f"onehot:{s['map_transient_to_one_hot']}"
                if s.get("map_transient_to_one_hot") else
                f"canal:{s['transient_map_channel']}"
                if s.get("transient_map_channel") else "-")
        tr   = "sim" if s.get("transient") else "nao"
        print(f"{d:<62} transient {tr:<3} map {feat:<13} pares {n:>5}  "
              f"sucesso {sr:6.2f}%  passos/otimo {ratio:.3f}")


if __name__ == "__main__":
    main()
