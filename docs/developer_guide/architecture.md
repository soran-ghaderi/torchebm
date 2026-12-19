---
title: Architecture
description: Package layout and the base classes every component derives from
icon: material/folder-outline
---

# Architecture

The user-facing view is [Concepts](../concepts/index.md); this page is the
contributor view. The tree and the table below are generated from the
installed package at build time.

## Package layout

<!-- torchebm:tree packages -->

Mirror this layout under `tests/` when adding tests.

## Core abstractions

One base class per component, with the first line of its docstring:

<!-- torchebm:table contracts -->

String registries (`get_integrator`, `get_coupling`, `get_interpolant`) make
each component addressable by name; `resolve_*` helpers validate instances
against the family a consumer requires. Every component exported through
`torchebm.*.__init__` is auto-discovered by the benchmark suite (see
[Performance and Benchmarking](performance.md)).
