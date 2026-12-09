"""Compatibility of exact source revisions reviewed for this storage change."""

from .paths import module_path

# Each pair identifies the exact source before and after this storage-only refactor.
# Keep scientific inputs, manifests and recorded digests subject to their usual checks.
COMPATIBLE_SOURCES = {
    module_path("analise_precisao"): (
        "dad01c74d779660afa5b2041b2a82d40de0680ba6dbcde3baf87ffa4b1a45909",
        "53004c0a7dad15a2bd907d735d2f8979fd139327f285cc874b6dd589907807a0",
    ),
    module_path("build_variables_tex"): (
        "e4ffc6670650b7799dadd5ba637377b701bf640c23c1146778c7898612de8ecd",
        "e4e4a5c5b710bf4e2d29858ab8ec8ebb3fafec8e5544f90561a916b4e5ca72ad",
    ),
    module_path("filtragem_nuvens"): (
        "3fb5b3bc6b1c60721eb952c44bdf81845e39ca31e6bf3662d37207b812d332b1",
        "772a2346550ed9fcd0978c7a4b0e90876e0593b1c2bf431d8cfd4fe6d3edd879",
    ),
    module_path("interface_openmvs"): (
        "7557e51e01695405f9af72553758f18a3aa7bbb522c8623e5256bb2251078897",
        "32643039afc5f50286fa2c7be46c6a93045cef649475cada717d71fb8efaa1d2",
    ),
    module_path("paths"): (
        "9af5689a8b95b705c5b3d3cd27f65cc57481da1806e1a5487250edbfaad2e0c5",
        "6492110ce2067c58024f09dbbdaa6859cfbb9f48611c275f8e170c6fca428524",
    ),
    module_path("preparacao_imagens"): (
        "404da7b4e94289d88b8f4488649ce85e5f0909ab478bf92aa1a6ddc893b4f657",
        "0c5110c375aa2634347e782d98165e6ee7a955487b286825f126338adacc319a",
    ),
    module_path("reconstrucao_densa"): (
        "cd9aa2741fe8e094ffbf69c51fdcc4e89c6b90077b25d9e8cd49fc797bd5d951",
        "218e631c3e85930e3380e57a041f29825bf1e50373a969996152cf7ae36ebba1",
    ),
    module_path("reconstrucao_sfm"): (
        "28f435e1b8de2486de1ca892ae70b806afa4f74bdb7e85330707b09f558b3577",
        "f911b5d0aabc55b745e3ac001a691d86387c5f58f6188ab360c669dd754faaec",
    ),
    module_path("reconstrucao_telhados"): (
        "cdf4c66785dbb941ed8d527a9c4aeb630bfb04d2e1aea9d7ecbcd56946ba3654",
        "3df360bb3dea4428762ec109ec9ac4866aae4e9dc9bef24457ef6a4fa729e2aa",
    ),
    module_path("reconstrucoes_experimentais"): (
        "752dd8257a78044bc5574b1fea3eb8db7fd3d86cb13763c11b2c01d0737e977e",
        "39f0a61f31f907cdd28d6760a10a76ccf4169dc66cc0c330d2e0ae50d7a730ff",
    ),
    module_path("revisao_observacoes"): (
        "38130d06661c6289cf79e86700b7874a920b6dc0323d6f361a1f93792e51b301",
        "4182fddddee56969398f5e77ef630449baff9b8f7e03a5f7d0245ab88b1de717",
    ),
    module_path("visualizacao_preparacao"): (
        "6c1cfb38127c7210993284ff3b39114a31d391a54726e2e80154a53b3db1ef78",
        "b536614f8578b63abfc35ce34f4ed4ecba021292ac3b474f1747d611cfd5828a",
    ),
    module_path("visualizacao_sfm"): (
        "9da2d7a3063d7cdb42c277e93e96e9dccb88beb38985c56d97e9e9400a2a4eb5",
        "9a44587d038c8d6cb4d06eb81e67dfe2cb60852d53353ca8d1e33393caab9a3d",
    ),
}


def checkpoint_source_hash(path, observed):
    """Reuse a legacy identity only for the explicitly reviewed source bytes."""
    pair = COMPATIBLE_SOURCES.get(str(path))
    return pair[0] if pair and pair[1] == observed else observed


def source_matches(path, recorded, observed):
    return observed == recorded or COMPATIBLE_SOURCES.get(str(path)) == (recorded, observed)


def source_maps_match(recorded, observed):
    """Compare a manifest's module basenames to the current source digests."""
    return recorded.keys() == observed.keys() and all(
        source_matches(module_path(name.removesuffix(".py")), recorded[name], digest)
        for name, digest in observed.items()
    )
