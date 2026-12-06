# JIIS format check, 2026-12-07

Source: the live JIIS submission guidelines,
https://link.springer.com/journal/10844/submission-guidelines (read 2026-12-07).

| Rule on the page | Before this check | Now |
|---|---|---|
| "25 page limit ... (including references, tables, and figures)" | 25 pages | 24 pages |
| "LaTeX files are the only acceptable file format" | LaTeX | same |
| "Springer's LaTeX macro package ... formatting option 'smallcondensed'" | svjour3, smallcondensed | same (see note 1) |
| "Reference citations in the text should be identified by numbers in square brackets"; "entries ... numbered consecutively" | **author-year, (Cheng et al. 2025)** | **fixed**: numbered, [4], [13, 14]; "Matena and Raffel [19]" style where the authors are named |
| "please always include DOIs as full DOI links" | DOIs printed as "DOI 10...." on 4 entries | **fixed**: https://doi.org/... on 11 entries; 7 DOIs added, each checked against Crossref (title and first author match) |
| Abstract 150 to 250 words | 247 | same |
| 4 to 6 keywords | 6 | same |
| Headings decimal, at most three levels | two levels | same |
| Title page: names, affiliations, corresponding author's e-mail, ORCIDs | present | same |
| "Statements and Declarations" heading before the references (funding, competing interests, ethics, data, author contributions) | present | same |
| Use of an LLM documented in the manuscript | in Statements and Declarations, "Use of AI tools" | same (see note 2) |
| Supplementary material cited in text as "Online Resource" | "Appendix X of the supplement" (10 places) | **fixed**: "Appendix X of Online Resource 1" |
| Supplementary files named "ESM_1.pdf", ... | 02_online_resource_1.pdf | **fixed**: ESM_1.pdf |
| No subfolders in the LaTeX upload; source with all style files and figures plus a compiled PDF | flat zip | same, rebuilt and checked against the PDF |
| Funding, competing interests, author contributions also entered in the submission form | not part of the files | do it in the form |

## Notes, decisions for the authors

1. The page says both "we encourage authors to use the Springer Nature LaTeX
   template" and, in its journal-specific section, "use Springer's LaTeX macro
   package and choose the formatting option 'smallcondensed'". The second is the
   svjour3 class we use, so we kept it. Moving to sn-jnl would mean a new layout
   and a new page count, for a template the page only recommends.
2. The page says LLM use "should be properly documented in the Methods section
   (and if a Methods section is not available, in a suitable alternative
   part)". The paper has no section called Methods, and the statement sits in
   Statements and Declarations. If you prefer, one sentence can be added to
   Section 3, where the experimental setup starts.
3. The page says acknowledgments go "in a separate section on the title page".
   Ours is the last item of Statements and Declarations, which is where
   svjour3 papers usually carry it. Editorial Manager also asks for it, and the
   production team places it at acceptance.

Build: `bash paper/jiis/build.sh`, then `python paper/jiis/make_submission.py`.
Main paper 24 pages, supplement 20, 0 undefined references, 0 overfull boxes,
`verify_claims.py` all pass.
