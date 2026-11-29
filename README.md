# Benchmarking LLM Text Watermarking Algorithms

## Abstract:

Reliably detecting AI generated content is both critical and challenging as Generative AIs become widespread.

In this project, I will implement and compare different text watermarking algorithms using an Open Pre-trained Transformer (OPT) language model to determine which approach works best in practice.

Using a custom, hardware-efficient testing framework, I will embed watermarks during text generation and simulate user edits such as paraphrasing and word deletion. Evaluating these methods across strict reproducibility standards reveals the exact trade-offs between detection reliability, edit resilience, and text fluency.

## Scope:

* Functional:
    * Watermark Embedding
    * Watermark Detection
    * Edit Simulation
    * Metric Calculation
        * Detection Accuracy
        * Text Fluency
    * Backend Integration

* Non-functional:
    * Hardware Efficiency
    * Execution Speed
    * Strict Reproducibility
    * Extensibility
    * Usability Logging

* Phase 1: Research
    * Research watermarking methods
    * Understand concepts and maths

* Phase 2: Feasibility
    * Investigate llama.cpp
    * Select watermarking methods to implement

* Phase 3: Development
    * Implement watermarking methods
    * Test implementation
    * Create new watermarking method (optional)
    * Integrate llama.cpp

* Phase 4: Evaluation
    * Design experiments (reproducibility)
    * Compare results
    * Analyze and explain
    * Write report and create presentation
