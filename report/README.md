# Report

The report uses the downloaded TeXiS template. The main text is in Spanish,
with bilingual summaries and English versions of the introduction and conclusions.

Start with `main.tex`. Cover details are in `metadata.tex`, chapter sources
in `sections/`, and bibliography entries in `references.bib`.

## Build

Requires a TeX distribution providing pdfLaTeX, BibTeX, latexmk, and the
packages used by the template. Python dependencies do not install these tools.

From the repository root:

```sh
cd report
latexmk main.tex
```

The PDF is written to `build/main.pdf`. Generated files in `build/` are
ignored by Git. `.latexmkrc` configures PDF output and creates the directory
needed for the template's auxiliary files.

## VS Code

LaTeX Workshop uses the same TeX tools; the extension does not install them.
Open `main.tex` and run **LaTeX Workshop: Build LaTeX project**.
Workspace settings keep its PDF and auxiliary files in `build/`.

## Draft status

The introduction is drafted in Spanish and English. The summaries are
provisional; the remaining chapters contain outlines and current implementation
notes. Experimental results and final conclusions have not been written.

Confirm the submission date and examination period in `metadata.tex`.
Current academic-year requirements still need checking against the regulations.

The original template support files are in `TeXiS/`, with attribution in
[NOTICE.md](TeXiS/NOTICE.md).
