# Data and privacy statement

## Data access

The training and evaluation datasets are not redistributed here. FOMO300K and the clinical cohorts must be obtained from their original custodians under their own access conditions and licences. The official RadFM weights are also not redistributed.

This repository contains aggregate summaries rather than subject-level records. No MRI volume, participant identifier, case list, embedding, prediction, or model checkpoint is included.

## Privacy boundary

Before publication, the release was checked for:

- absolute workstation, server, and scratch paths;
- credentials, access tokens, and private keys;
- participant identifiers and subject-level outputs;
- raw or derived medical images;
- model checkpoints and restricted manifests.

Scripts use explicit placeholders for local paths where full analysis requires restricted inputs. They do not download or reveal those inputs.

## Interpretation

The aggregate results are research outputs, not clinical advice. Diagnostic labels and cohort metadata remain subject to the terms of their source datasets.
