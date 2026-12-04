# Zenodo DOI release procedure

This repository is public, but no DOI has been issued yet. Do not create the first archival release until the source audit, ablation rerun, binary result archive, and licensing decision are complete.

## One-time Zenodo/GitHub connection

1. Sign in to Zenodo using the account that owns or administers the GitHub repository.
2. Open the Zenodo GitHub integration page from the profile menu.
3. Use **Sync now** to refresh the accessible GitHub repositories.
4. Enable `masoud687-rgb/RACFormer-AEU` with its toggle.
5. Confirm that the repository appears as enabled.

Zenodo's current help page documents the repository enablement process: https://help.zenodo.org/docs/github/enable-repository/

## Create the archival DOI

1. Confirm that the final release files, figures, and five-seed results archive are part of the GitHub repository or release archive. The draft `.zenodo.json` in this repository pre-fills the title, creators, affiliations, description, keywords, related GitHub identifier, and provisional development version. Update its version before the final GitHub Release. When both `.zenodo.json` and `CITATION.cff` exist, Zenodo uses `.zenodo.json` metadata for release archiving and ignores CFF; GitHub can still use `CITATION.cff` to display citation suggestions.
2. Confirm that the software license has been approved by both authors and add the corresponding license file. The draft metadata intentionally does not choose a license.
3. Update `CITATION.cff` with the stable release version and release date.
4. Create a GitHub Release (for example, `v1.0.0`) from the final commit.
5. Zenodo should ingest and archive the new GitHub release and issue a version-specific DOI. Verify the record metadata and files on Zenodo before citing it.
6. Add the DOI badge/link to the README and replace the pending Data Availability wording in the manuscript with the DOI and GitHub URL.

Zenodo's GitHub integration archives new releases after the repository is enabled. See: https://help.zenodo.org/docs/github/ and https://docs.github.com/en/repositories/archiving-a-github-repository/referencing-and-citing-content

## Current blocker

A versioned archival release is intentionally pending. The three-seed ablation results remain under independent rerun, the three figure images and 97-file unseen-SNR archive are not yet in the GitHub file tree, and the license has not yet been selected with both authors' agreement. No DOI should be claimed before Zenodo confirms the archived record.
