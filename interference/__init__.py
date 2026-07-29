"""
Interference: measuring LLM inference trade-offs on one 8GB laptop GPU.

This package is the reusable library — the prefill/decode loop, model
registry, workloads, scheduler and report builder. Things you actually run
live in `benchmarks/`.

The split matters as the project grows: comparing a serving engine (vLLM,
SGLang) against the hand-rolled baseline has to reuse the *same* workloads,
the *same* grading and the *same* report generator, or the comparison is not
apples-to-apples. Organising by role rather than by milestone keeps that
sharing natural.
"""
