# Manuscript

`main.tex` is the revised Ambiguity-Bench demonstration manuscript. It retains
both introduction examples, the demonstration walkthrough, the main results
table, and all five appendices. The appendices are included directly in this
file rather than through separate `\input` dependencies.

Compile from this directory after supplying the original official COLING 2027
style files and complete `references.bib` from the manuscript project:

```sh
cd paper
latexmk -pdf main.tex
```

Figure paths resolve to `../figures/`. The official `coling.sty`, its
bibliography style, and the complete bibliography were not present in the
supplied working files and are not reconstructed here. The partial
`reference_fragments.bib` contains only the available introduction references;
it does not replace `references.bib`.

The main text was shortened for a six-page target, with detailed construction
and reading-ID F1 material moved to appendices. **Exact pagination remains
unverified** until compilation with the actual style and bibliography.

The original title and author/affiliation/contact fields remain placeholders.
Source comments flag facts requiring confirmation before submission: full
corpus recording/redistribution consent, compensation amounts/currencies,
applicable ethics review, licenses and accessible release locations. No
missing approvals, licenses or participant counts have been invented.
