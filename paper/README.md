# Scientific article sources

Build from the **repository root** with the project environment active. Tectonic fetches its TeX bundle on the first build and runs BibTeX and the necessary passes automatically.

| Output | Purpose | Command |
|---|---|---|
| `paper/manuscript.pdf` | Journal submission manuscript | `make manuscript` |
| `paper/preprint.pdf` | EarthArXiv-oriented preprint | `make preprint` |
| `paper/article.pdf` | Independent editorial layout | `make article` |
| `paper/article-demo.pdf` | Bilingual synthetic design specimen | `tectonic -X compile paper/article-demo.tex` |

The direct editorial build is `tectonic -X compile paper/article.tex`. The root Makefile includes the editorial article in `all` and `clean`. The separate illustrative PDF is rebuilt explicitly. See [REPRODUCING.md](../REPRODUCING.md) in the full repository for the environment.

## Shared material

Edit `content.tex` for the body and optional end sections, `abstract.tex` for the main abstract, `abstract-plain.tex` for an accessible summary and `information.tex` for authors, affiliations, correspondence, ORCIDs, keywords, short title and year. The front matter uses the existing commands, including `\Corresponding` which may link `\Email`. Set unused fields to empty. Keep PDF author names in plain text using `\PdfAuthors`. Author--year citations use `\citet` and `\citep`, `references.bib` and `apalike-doi.bst`. The style supports DOI, URL and book ISBN fields through that existing bibliography style.

The supplied article still contains CompGeoLab's stock prose, citation, metadata and Latin filler. With the stock title, the editorial entry point produces a labelled English proof and neutralises the example front matter and archive links. Replace the shared sample text and metadata together when preparing an actual paper. The separate demonstration has its own text, authors and plots.

The editorial build reads `variables_all.tex` once. Use the commands defined
there in the body. The SfM/MVS publication routines prepare figures and
macros under [diagnostics/](../diagnostics/README.md) and copy the eligible
bundle to `figures/` and `variables/`. The bundle includes a regenerated
`variables_all.tex`. To rebuild just the aggregate from the published
snippets, run `python -m photogrammetry_lab.build_variables_tex` from the
repository root. The two older entry points do not explicitly load the
aggregate.

A copy of this directory with the published assets builds with
`tectonic -X compile article.tex` from within the copy.

## Editorial settings

Load the information file before the style so project metadata takes precedence over optional defaults. Use `brazil` or `english` as the package option. Automatic captions, bibliography headings, hyphenation and PDF language follow the selected language. Text inside supplied metadata is authored text: translate correspondence labels there. For a second abstract, set its filename and translated keywords. The main abstract must be in the selected language. The two summaries share a row, stacked internally within their own column. With only one summary, it spans the opening. Keep both short enough for the opening to leave room for the first section.

```tex
\input{information}
\usepackage[brazil]{article-style}
\ArticleColor{235258} % use 000000 for black
\renewcommand{\ArticleType}{Nota técnica}
\renewcommand{\AlternateTitle}{Optional English title}
\renewcommand{\SecondAbstract}{abstract-en}
\renewcommand{\SecondKeywords}{photogrammetry, roof outlines}
\renewcommand{\PlainAbstract}{abstract-plain}
\renewcommand{\PdfAuthors}{Full names without affiliation markers}
```

Article type, alternate title, plain abstract and second summary default to empty. Omit their settings for a shorter opening. New projects can provide an ORCID using `\orcidlink{<real identifier>}` alongside a name or use the shared ORCID list. Review all metadata before releasing a PDF. For optional final sections, use ordinary `\section*{Data availability}`, `\section*{Funding}` or the heading appropriate to the statement supplied. Start numbered appendices with `\appendix`.

## Figures, tables and equations

Use the available vector PDF for scientific plots. In a single column `\linewidth` equals the column width. For a full-width float change **both** environment delimiters to `figure*` or `table*`. Place labels after captions. Wide floats may move to the next page. Place their source close to their first mention. See `demo/body.tex` for a paired panel with independent subcaptions, a table note and decimal alignment.

```tex
\begin{figure}[tb]
  \centering
  \includegraphics[width=\linewidth]{figures/my-map.pdf}
  \caption{Map caption.}\label{fig:map}
\end{figure}

\begin{table}[tb]
  \centering
  \caption{Station heights.}\label{tab:height}
  \begin{tabular}{@{}l S[table-format=2.2]@{}}
    \toprule Station & {Height (m)} \\ \midrule
    A & 12.00 \\ \bottomrule
  \end{tabular}
\end{table}
```

For a short derivation use `aligned` or `split` inside `equation`. Use `align` for separately numbered lines. For a long expression with one number, the following float allocates the full text width and preserves the equation counter and hyperlink. Cite it by number: like a figure, it may land after a later equation. If reading order is essential, break the expression in place with `multline` instead.

```tex
\begin{wideequation}\label{eq:wide}
  \mathbf{C}_{\hat x}=(\mathbf{A}^{\mathsf T}\mathbf{P}\mathbf{A})^{-1}
\end{wideequation}
```

A `table*` fits width but cannot split vertically. For a multi-page table, start a single-column appendix with `\onecolumn`, use `longtable` directly (outside a float), repeat the header with `\endfirsthead` and `\endhead`, and resume with `\twocolumn` when needed. These switches deliberately start fresh pages. For an oversized map use a single-column page, `\begin{landscape} ... \end{landscape}` and a normal figure. Keep its caption inside the rotated page.

## Reuse and design

Copy the editorial entry point, style, three local support files (`apalike-doi.bst`, `natbibspacing.sty`, `orcidlink.sty`) and shared content into another paper. Carry over the consolidation step only for projects with computed variables. Page furniture belongs in `article-style.sty`: A4, 19 mm side margins, 7 mm gutter, 10 pt Latin Modern text with matching OpenType mathematics. File-based font loading uses the TeX bundle. Body text stays black. A single accent identifies section headings, links and the opening rule.

Two published examples informed the opening hierarchy: the author and affiliation block followed by a summary in [Wu et al., GJI](https://doi.org/10.1093/gji/ggae220), and the compact keyword and abstract treatment in [Stanley and Laefer, ISPRS JPRS](https://par.nsf.gov/servlets/purl/10293986). The bilingual paired abstracts, palette and running heads are specific to this template.

The synthetic source, numeric definitions and Matplotlib generator are in `demo/`. Run `python paper/demo/plots.py` to regenerate its vector figures. They are shipped prebuilt for a TeX-only compile.

The final demonstration appendix contains a 61-station register with repeated column headings. Comment out the station-register input in the demonstration entry point for the compact two-page version.

Other published layouts consulted include the abstract treatment in [Geophysics](https://gif.eos.ubc.ca/sites/default/files/Li_1998a.pdf), the title and summary in [The Photogrammetric Record](https://w3.ual.es/GruposInv/ProyectoCostas/phor704.pdf), and the opening material in [Computers & Geosciences](https://doi.org/10.1016/j.cageo.2022.105161) and [Remote Sensing of Environment](https://doi.org/10.1016/j.rse.2021.112540). The distinction between a technical abstract and other reader-facing material is also illustrated by articles in [JGR: Solid Earth](https://doi.org/10.1029/2020JB021319) and [Earth and Space Science](https://doi.org/10.1029/2024EA004082).
