"""Encode small notebook previews while keeping the scientific rasters on disk."""

from base64 import b64encode
from dataclasses import dataclass
from html import escape
from io import BytesIO
from pathlib import Path

from IPython.display import HTML, Image as NotebookImage, display
from PIL import Image

PREVIEW_MAX_SIZE = 1000
PREVIEW_JPEG_QUALITY = 75
SHOW_PREVIEWS = True

# These exports contain photographs, depth rasters or rasterized point clouds.
_JPEG_SUFFIXES = (
    "-feicao", "-feicoes", "-fotografias", "-mapas",
    "-nuvem-planta", "-nuvens-planta", "-nuvem-3d",
)


@dataclass(frozen=True)
class ImagePreview:
    data: bytes
    format: str
    size: tuple[int, int]


def _max_size(value):
    size = PREVIEW_MAX_SIZE if value is None else value
    if not isinstance(size, int) or size < 1:
        raise ValueError("Informe a dimensão máxima da miniatura em pixels inteiros positivos.")
    return size


def _image_format(path, source_format, has_transparency):
    if has_transparency:
        return "png"
    stem = path.stem.casefold() if path else ""
    if source_format == "JPEG" or stem.endswith(_JPEG_SUFFIXES) or "-correspondencias-" in stem:
        return "jpeg"
    return "png"


def make_image_preview(source, *, max_size=None, jpeg_quality=None, format=None):
    """Make a bounded PNG or JPEG thumbnail from a path or encoded raster bytes."""
    limit = _max_size(max_size)
    quality = PREVIEW_JPEG_QUALITY if jpeg_quality is None else jpeg_quality
    if not isinstance(quality, int) or not 1 <= quality <= 100:
        raise ValueError("Informe uma qualidade JPEG inteira de 1 a 100.")
    if format not in (None, "jpeg", "png"):
        raise ValueError("Use jpeg ou png como formato da miniatura.")

    path = None if isinstance(source, bytes) else Path(source)
    try:
        with Image.open(path if path is not None else BytesIO(source)) as original:
            has_alpha = any(band.upper() == "A" for band in original.getbands())
            if has_alpha or "transparency" in original.info:
                image = original.convert("RGBA")
                transparent = image.getchannel("A").getextrema()[0] < 255
            else:
                transparent = False
                image = original.convert("L" if original.mode in ("1", "L") else "RGB")
            if image.mode == "RGBA" and not transparent:
                image = image.convert("RGB")
            encoding = format or _image_format(path, original.format, transparent)
            image.thumbnail((limit, limit), Image.Resampling.LANCZOS)

        if encoding == "jpeg" and image.mode == "RGBA":
            background = Image.new("RGB", image.size, "white")
            background.paste(image, mask=image.getchannel("A"))
            image = background
        image.info.clear()
        with BytesIO() as buffer:
            options = {"quality": quality} if encoding == "jpeg" else {}
            image.save(buffer, format=encoding, optimize=True, **options)
            return ImagePreview(buffer.getvalue(), encoding, image.size)
    except (OSError, Image.DecompressionBombError) as error:
        label = str(path) if path is not None else "imagem em memória"
        raise OSError(f"Não foi possível gerar a miniatura de {label}: {error}") from error


def _original_link(path, label=None):
    path = Path(path).resolve()
    return f'<a href="{escape(path.as_uri())}"><code>{escape(label or str(path))}</code></a>'


def _display_preview(preview, original):
    if preview is not None:
        display(NotebookImage(data=preview.data, format=preview.format))
    if original is not None:
        display(HTML(f"Original: {_original_link(original)}"))


def display_image_preview(path, *, max_size=None, jpeg_quality=None, format=None, show=True):
    """Show compressed bytes and the path to the original raster."""
    preview = None
    if SHOW_PREVIEWS and show:
        preview = make_image_preview(path, max_size=max_size, jpeg_quality=jpeg_quality, format=format)
    _display_preview(preview, path)


def display_figure_preview(
    fig, *, source=None, original=None, max_size=None, jpeg_quality=None, format=None, show=True,
):
    """Show a static Matplotlib figure, reusing its exported PNG when supplied."""
    import matplotlib.pyplot as plt

    preview = None
    try:
        if SHOW_PREVIEWS and show:
            limit = _max_size(max_size)
            if source is None:
                with BytesIO() as buffer:
                    dpi = min(fig.dpi, limit / max(fig.get_size_inches()))
                    fig.savefig(buffer, format="png", dpi=dpi, bbox_inches="tight")
                    raster = buffer.getvalue()
            else:
                raster = source
            preview = make_image_preview(raster, max_size=limit, jpeg_quality=jpeg_quality, format=format)
    finally:
        # The inline backend flushes remaining open figures at the end of each cell.
        plt.close(fig)
    _display_preview(preview, source if original is None else original)


def _gallery_order(path, priority):
    for rank, name in enumerate(priority):
        if path.stem == name or path.stem.endswith(f"-{name}"):
            return rank
    return len(priority)


def _gallery_tile(path, label, max_size, jpeg_quality):
    link = _original_link(path, label)
    try:
        preview = make_image_preview(path, max_size=max_size, jpeg_quality=jpeg_quality)
    except OSError:
        return f"<figure><figcaption>{link} · miniatura indisponível</figcaption></figure>"
    data = b64encode(preview.data).decode("ascii")
    return (
        '<figure style="flex:1 1 300px;max-width:460px;margin:0;overflow-wrap:anywhere">'
        f'<img src="data:image/{preview.format};base64,{data}" alt="{escape(path.name)}" '
        f'width="{preview.size[0]}" style="max-width:100%;height:auto" loading="lazy">'
        f"<figcaption>{link}</figcaption></figure>"
    )


def display_image_gallery(paths, *, show=True, limit=None, priority=(), max_size=None, jpeg_quality=None):
    """Show a compact gallery and link every original, including images beyond the limit."""
    if limit is not None and (not isinstance(limit, int) or limit < 0):
        raise ValueError("Informe um limite não negativo de miniaturas ou use None.")
    originals = [Path(path).resolve() for path in paths]
    if not originals:
        display(HTML("<p>Nenhuma figura registrada.</p>"))
        return
    if priority:
        originals.sort(key=lambda path: _gallery_order(path, priority))
    visible = originals[:limit] if SHOW_PREVIEWS and show else []
    hidden = originals[len(visible):]
    directories = {path.parent for path in originals}
    shared = next(iter(directories)) if len(directories) == 1 else None

    contents = []
    if shared:
        contents.append(f"<p>Arquivos originais em {_original_link(shared)}</p>")
    if visible:
        tiles = [
            _gallery_tile(path, path.name if shared else None, max_size, jpeg_quality)
            for path in visible
        ]
        contents.append(f'<div style="display:flex;flex-wrap:wrap;gap:1em">{"".join(tiles)}</div>')
    if hidden:
        paths = "".join(f"<li>{_original_link(path, path.name if shared else None)}</li>" for path in hidden)
        opened = "" if visible else " open"
        contents.append(
            f"<details{opened}><summary>Figuras sem miniatura ({len(hidden)})</summary><ul>{paths}</ul></details>"
        )
    display(HTML("".join(contents)))


def _staged_article_original(png):
    figures = png.parent
    stage = figures.parent.parent
    if (figures.name, figures.parent.name) == ("figures", "paper") and stage.name.startswith((".07c-", ".07e-")):
        return stage.parent / "paper" / "figures" / png.name
    return png


def prefer_diagnostic_paths(directory, figures):
    """Show the stable diagnostics path when it refers to this exact figure."""
    out = []
    for original in figures:
        candidate = directory / original.name
        if candidate.is_file() and candidate.resolve() == original.resolve():
            out.append(candidate)
        else:
            out.append(original)
    return tuple(out)


def publish_article_figure(fig, directory, name, *, original_directory=None):
    """Save the article figure and display a thumbnail of its exported PNG."""
    from .plotting import save_figure_pair

    directory.mkdir(parents=True, exist_ok=True)
    _, png = save_figure_pair(fig, directory, name, transparent=False)
    original = _staged_article_original(png) if original_directory is None else original_directory / png.name
    display_figure_preview(fig, source=png, original=original)


def publish_titled_figure(fig, name, title, *, directory, relative_dir, figure_paths, prefix, original_directory=None):
    """Save a titled figure, register its publication paths and show a preview."""
    from .plotting import save_figure_pair

    fig.suptitle(title, fontsize=12)
    pdf, png = save_figure_pair(fig, directory, prefix + name)
    figure_paths.extend(relative_dir / path.name for path in (pdf, png))
    original = _staged_article_original(png) if original_directory is None else original_directory / png.name
    display_figure_preview(fig, source=png, original=original)


def display_camera_figure(fig, name, *, directory, figure_files):
    """Save the camera diagnostic and display its preview."""
    from .plotting import save_figure_pair

    pdf, png = save_figure_pair(fig, directory, name)
    figure_files.extend((pdf, png))
    display_figure_preview(fig, source=png)


def _bind_legacy_plotting():
    from . import plotting

    # 07C and 07E verify the exact source of their published notebooks. Keep
    # those imports working with previews while retaining their export code.
    plotting.publish_article_figure = publish_article_figure
    plotting.publish_titled_figure = publish_titled_figure
