"""
JEDI: Joint Embedding Diffusion World Model for Online Model-Based RL
----------------------------------------------------------------------
Reimplementation from the paper text (Lim, Shah, Ikram, Yu, Ma, Leong, Liu;
arXiv:2605.13013v1). No official code release exists at the time of writing,
so this is a from-scratch reconstruction built strictly from:
  - the architecture tables (Table 2, Table 3)
  - Algorithm 1 (pseudocode in Appendix A.3)
  - the loss equations (Eq. 6-9)
  - the stated relationship to the DIAMOND codebase (Alonso et al. 2024),
    which JEDI is explicitly described as being built on top of.

See README.md at the repository root for a complete, explicit list of every
assumption, simplification, and design choice made where the paper is
underspecified. These are also flagged inline with `# ASSUMPTION:` or
`# SIMPLIFICATION:` comments at the exact site of the decision.
"""

__version__ = "0.1.0"
