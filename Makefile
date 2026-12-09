# Rules for compiling the PDF from the LaTeX sources and displaying the output

# Variables
###############################################################################
### Git tags for different revisions
SUBMITTED = submitted-gji
### Documents to build
PDF = paper/article.pdf paper/preprint.pdf paper/manuscript.pdf paper/cover-letter.pdf
### File Types (for dependencies)
TEX = $(filter-out paper/article-demo.tex $(PDF:.pdf=.tex), $(wildcard paper/*.tex))
TEXVARS = $(wildcard paper/variables/*.tex)
BIB = $(wildcard paper/*.bib)
FIG = $(wildcard paper/figures/*)
PROCESSED = data/processed
SELECTION = $(PROCESSED)/06_selecao_edificacoes
# For word counting, how many words does the journal consider for each figure
WORDS_PER_FIGURE = 300


# Main targets
###############################################################################
preprint: paper/preprint.pdf

manuscript: paper/manuscript.pdf

.PHONY: article
article: paper/article.pdf

paper/article.pdf: paper/article-style.sty paper/variables_all.tex paper/apalike-doi.bst paper/natbibspacing.sty paper/orcidlink.sty

# Use this to make a version with marked changes after the first reviews
diff-submitted: paper/manuscript-diff-$(SUBMITTED).pdf

letter: paper/cover-letter.pdf

all: $(PDF)

.PHONY: clean clean-outputs
clean:
	rm -f -- $(PDF) paper/misc/cover-letter.pdf paper/manuscript-diff-*.pdf paper/manuscript-diff-*.tex
	rm -rf -- paper/_diff

# Regenerable files. Keep source measurements, review decisions and backups.
clean-outputs: clean
	rm -f -- data/results/[0-9][0-9]_*/*.csv \
		$(PROCESSED)/00_conferencia_dados/*.csv $(PROCESSED)/01_calibracao_camera/*.csv \
		$(addprefix $(PROCESSED)/02_orientacao_exterior/,eop_auditoria.csv diagnostico_rotacoes.csv eixos_opticos.csv teste_ida_volta.csv) \
		$(PROCESSED)/03_validacao_pontos/*.csv $(PROCESSED)/03_validacao_pontos/configuracao.json \
		$(PROCESSED)/04_validacao_ampliada/*.csv $(PROCESSED)/04_validacao_ampliada/configuracao.json \
		$(PROCESSED)/05_recobrimentos/*.csv $(PROCESSED)/05_recobrimentos/*.wkt \
		$(PROCESSED)/05_recobrimentos/*.npz $(PROCESSED)/05_recobrimentos/configuracao.json \
		$(SELECTION)/observacoes_confirmadas.csv $(SELECTION)/configuracao.json
	@if [ -s "$(SELECTION)/historico_revisao.json" ] && [ -s "$(SELECTION)/vertices_referencia.csv" ]; then \
		rm -f -- "$(SELECTION)/plano_medicoes_vertices.csv"; \
	fi
	rm -f -- paper/figures/[0-9][0-9]-*.pdf paper/figures/[0-9][0-9]-*.png \
		paper/variables/[0-9][0-9]_*.tex paper/variables.tex paper/variables_all.tex

format:
	black code/photogrammetry_lab

# The lock file specifies all packages installed at their exact versions. This
# can be used to completely replicate the environment on another computer. See
# REPRODUCING.md
lock: conda-lock.yml

wordcount:
	@echo -n "Paper: "
	@echo $$((`detex paper/content.tex | wc --words` + `detex paper/abstract.tex | wc --words` + $(WORDS_PER_FIGURE) * `ls paper/figures/*.png | wc --lines`))
	@echo -n "Abstract: "
	@echo $$((`detex paper/abstract.tex | wc --words`))


# Rules for building PDFs
###############################################################################
%.pdf: %.tex $(TEX) $(BIB) $(FIG)
	@if test -f paper/.publication-update/pending/journal.json; then \
		python -m photogrammetry_lab.publicacao recover; \
	fi
	tectonic -X compile $<

paper/manuscript-diff-$(SUBMITTED).tex: paper/manuscript.tex $(TEX) $(BIB) $(FIG)
	cd paper \
		&& latexdiff-vc --git --flatten --force --dir=_diff --rev $(SUBMITTED) `basename $<` \
		&& cd .. \
		&& mv paper/_diff/*.tex $@

paper/misc/cover-letter.pdf: paper/misc/cover-letter.tex paper/information.tex
	tectonic -X compile $<

paper/variables.tex: $(TEXVARS)
	python -c 'from photogrammetry_lab.build_variables_tex import build_variables_tex; build_variables_tex("paper/variables", "paper/variables.tex")'

# Rules for generating results and other files
###############################################################################
conda-lock.yml: environment.yml
	conda-lock -f $<
