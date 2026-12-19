# Grid metadynamics

For long MD runs use `GridMetadynamics` from turbomace.md with the same arguments as
Metadynamics plus `axes=[np.linspace(1, 5, 401)]` for a distance in Å. Supply one
uniform axis per CV, up to three. For torsions use a full turn in radians with
endpoint=False. Outside a nonperiodic axis the bias is zero and deposition is skipped.
Choose a range comfortably wider than the sampled region.

Each hill updates a cutoff box of nodal values and gradients. Interpolation uses
tensor-product cubic Hermite polynomials with zero mixed derivatives. Refining
the spacing improves accuracy. The normalization uses equal weights at grid
nodes. Rollback restores each affected cutoff box in reverse deposition order.
The undo buffer holds only the boxes that can change in one speculative chunk.
