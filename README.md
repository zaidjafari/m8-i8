# Module 8 Integration

## Overview
This service implements an end-to-end Retrieval-Augmented Generation RAG service using hybrid retrieval and groundedness scoring.

## Setup
To setup, run pip install -r requirements.txt

## How to Run It
Run via command line using python.

## Eval Output
The evaluation results compiled:
answer_keyword_recall_main: 0.0400
borderline_abstain_rate: 1.0000
mean_groundedness_main: 0.0920
mean_groundedness_borderline: 0.0000

## Known Limitations
The flan-t5-base model has a strict context limit and lower keyword recall performance.