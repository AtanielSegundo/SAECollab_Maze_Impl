import re

from sys import argv
from ablation.traversal import *
from pathlib import Path

# Tag de arquitetura gerado por ModelArch.tag, ex:
#   4_H0.5O1E0.5_HReLUOIdentityEReLU_HTOTET
_ARCH_TAG_RE = re.compile(r"^\d+_H.+O.+E.+_H.+O.+E.+_H[TF]O[TF]E[TF]$")


def discover_level(base: str, depth: int) -> list:
    """Nomes de diretorio no nivel `depth` abaixo de `base` (0 = filhos diretos).

    A arvore de resultados e
        <base>/<maze>/<repr>/<arch>/<insercao>/<layer_mode>/<mutacao>/<modelo>/
    entao o labirinto esta no nivel 0 e a representacao de estado no nivel 1.
    Ler do disco em vez de fixar os nomes evita o problema que os labirintos
    tinham: os filtros citavam small_eg/medium_eg/big_eg e o sweep dinamico usa
    tcc, entao o grafico saia vazio sem nenhum aviso.
    """
    out = set()

    def walk(d, lvl):
        try:
            entries = [e for e in os.scandir(d) if e.is_dir()]
        except OSError:
            return
        for e in entries:
            if lvl == depth:
                out.add(e.name)
            else:
                walk(e.path, lvl + 1)

    walk(base, 0)
    return sorted(out)


def arch_tag_parts(tag: str) -> dict:
    """Quebra um ModelArch.tag nas partes comparaveis (ativacoes e bias).

    Formato: <max_layers>_H<w>O<w>E<w>_H<act>O<act>E<act>_H<b>O<b>E<b>
    """
    parts = tag.split("_")
    if len(parts) < 4:
        return {}
    acts, bias = parts[2], parts[3]
    m = re.match(r"^H(.+)O(.+)E(.+)$", acts)
    return {
        "hidden_act": f"H{m.group(1)}" if m else None,
        "extra_act":  f"E{m.group(3)}" if m else None,
        "bias":       bias,
    }


def filters_if_varied(tags: list, part_key: str) -> dict:
    """Filtros para uma parte do tag de arquitetura, so se ela variar.

    Com um unico valor o grafico seria uma curva so rotulada como comparacao --
    pior que nao existir, porque parece um resultado.
    """
    values = sorted({p for t in tags
                     if (p := arch_tag_parts(t).get(part_key))})
    if len(values) < 2:
        return {}
    return {v: SearchFilter(v) for v in values}


def discover_arch_tags(base: str) -> list:
    """Tags de arquitetura realmente presentes na arvore de resultados.

    Antes esta lista vinha fixa no codigo, com os quatro tags do
    fast_experiment_1 original. Qualquer mudanca em ARCHITECTURES fazia os
    filtros pararem de casar em silencio: o sweep dinamico usa duas
    arquiteturas e so uma delas tinha tag na lista, entao o grafico
    'compared_archs' saia com uma curva so. Ler do disco evita isso.
    """
    found = set()
    for _, dirnames, _files in os.walk(base):
        for d in dirnames:
            if _ARCH_TAG_RE.match(d):
                found.add(d)
    return sorted(found)


def get_best_metrics(base_path: str):
    print("TODO: IMPLEMENT FITNESS FUNCTION")
    exit(-1)
    pass

def main(*args, **kwargs):
    search_base = kwargs.get("base", None) 
    output_dir  = kwargs.get("out_dir", None)
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True,exist_ok=True)

    search_targets = {
        "baseline": "dense_model/metrics.csv",
        "sae": "sae_tolerance_model/metrics.csv"
    }

    if not os.path.exists(search_base):
        print(f"[ERROR] Invalid Path: {search_base}")
        return

    if os.path.isfile(search_base):
        search_filters = {
            "ALL": SearchFilter("metrics.csv"),
        }
        out_file = output_dir / 'test.png'
        ablation_traverse(os.path.dirname(search_base),search_targets,search_filters,out_file)
        return

    mazes = discover_level(search_base, 0)
    reprs = discover_level(search_base, 2)
    arch_tags = discover_arch_tags(search_base)
    print(f"[INFO] Labirintos    ({len(mazes)}): {', '.join(mazes) or '-'}")
    print(f"[INFO] Representacoes({len(reprs)}): {', '.join(reprs) or '-'}")
    print(f"[INFO] Arquiteturas  ({len(arch_tags)}):")
    for t in arch_tags:
        print(f"         {t}")

    if len(mazes) >= 1:
        search_filters = {m: SearchFilter(f"/{m}/") for m in mazes}
        out_file = output_dir / 'compared_maps.png'
        ablation_traverse(search_base,search_targets,search_filters,out_file)

    search_filters = {
        "M1": SearchFilter("M1"),
        "M2": SearchFilter("M2"),
        "M3": SearchFilter("M3"),
        "M4": SearchFilter("M4")
    }
    out_file = output_dir / 'compared_methods.png'
    ablation_traverse(search_base,search_targets,search_filters,out_file)

    search_filters = {
        "Curriculum"    : SearchFilter("curriculum"),
        "Non Curriculum": SearchFilter("non_curriculum")
    }
    out_file = output_dir / 'compared_curriculum_learning.png'
    ablation_traverse(search_base,search_targets,search_filters,out_file)
    
    search_filters = {
        "Hidden": SearchFilter("Hidden"),
        "Normal": SearchFilter("Normal"),
        "Out"   : SearchFilter("Out"),
    }
    out_file = output_dir / 'compared_mutations.png'
    ablation_traverse(search_base,search_targets,search_filters,out_file)

    search_filters = {
        "ALT": SearchFilter("ALT"),
        "CNT": SearchFilter("CNT"),
        "CRT": SearchFilter("CRT"),
        "DRT": SearchFilter("DRT"),
    }
    out_file = output_dir / 'compared_insertion_modes.png'
    ablation_traverse(search_base,search_targets,search_filters,out_file)

    if arch_tags:
        search_filters = {f"Arch{i+1}": SearchFilter(t)
                          for i, t in enumerate(arch_tags)}
        out_file = output_dir / 'compared_archs.png'
        ablation_traverse(search_base,search_targets,search_filters,out_file)

        # Um arquivo por arquitetura, quebrando por tipo de insercao.
        for i, tag in enumerate(arch_tags):
            search_filters = {
                f"Arch{i+1}-{ins}": SearchFilter(tag, f"/{ins}/", require_all=True)
                for ins in ("ALT", "CNT", "CRT", "DRT")
            }
            out_file = output_dir / f'compared_arch{i+1}_insertion.png'
            ablation_traverse(search_base,search_targets,search_filters,out_file)
    else:
        print("[WARNING] Nenhum tag de arquitetura encontrado em "
              f"{search_base} -- graficos de arquitetura pulados.")

    for part_key, fname in (("extra_act",  "compared_extra_activation.png"),
                            ("hidden_act", "compared_hidden.png"),
                            ("bias",       "compared_bias.png")):
        search_filters = filters_if_varied(arch_tags, part_key)
        if not search_filters:
            print(f"[INFO] {fname}: pulado ({part_key} nao varia entre as "
                  f"arquiteturas do sweep)")
            continue
        ablation_traverse(search_base,search_targets,search_filters,
                          output_dir / fname)

    if len(reprs) >= 1:
        search_filters = {r: SearchFilter(f"/{r}/") for r in reprs}
        out_file = output_dir / 'compared_encodes.png'
        ablation_traverse(search_base,search_targets,search_filters,out_file)


    search_filters = {
        "ALL": SearchFilter("metrics.csv"),
    }
    out_file = output_dir / 'compared_sae_baseline.png'
    ablation_traverse(search_base,search_targets,search_filters,out_file)

if __name__ == "__main__":

    expected_args = {
        "base": "./test/333",
        "out_dir": "./traversal_plots/"
    }
    
    _args = argv[1:]
    for idx,(key,val) in enumerate(expected_args.items()):
        if idx >= len(_args): 
            break
        expected_args[key] = _args[idx]

    main(**expected_args)