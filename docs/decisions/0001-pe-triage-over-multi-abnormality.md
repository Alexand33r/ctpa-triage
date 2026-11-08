# 1. PE triage on CTPA over multi-abnormality chest CT

Date: 2026-11-07

## Status

Accepted

## Context

Two candidate problem framings were considered:

- Study-level pulmonary embolism (PE) triage on CT pulmonary angiography (CTPA), using the
  RSNA-STR Pulmonary Embolism CT dataset (RSPECT). RSPECT labels were assigned by expert thoracic
  radiologists, the studies come from 5 international sites, and the data is released under a
  non-commercial research license.
- Multi-abnormality classification on non-contrast chest CT, using CT-RATE. CT-RATE comes from a
  single center, its labels are derived from radiology reports by NLP, and it is already heavily
  benchmarked.

## Decision

Build study-level PE triage on CTPA using RSPECT.

Reasons:

- PE is a real clinical urgency, so worklist prioritization has a direct use.
- RSPECT labels come from expert thoracic radiologists rather than NLP extraction from reports.
- RSPECT includes indeterminate and image-quality labels, which provide built-in ground truth for
  abstention.
- An established external validation path exists through the Stanford INSPECT dataset.

## Consequences

- The RSPECT non-commercial data terms bind any model weights trained on it.
- Stanford is an RSPECT contributing site, so the independence of INSPECT as an external
  validation set must be handled explicitly.
