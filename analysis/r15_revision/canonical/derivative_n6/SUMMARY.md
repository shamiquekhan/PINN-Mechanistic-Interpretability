# R14.6a derivative-aware DAS replication

| Seed | Δ field | Δ PDE rel | Δ u_xx rel |
| --- | --- | --- | --- |
| 7 | +0.0115 | -17.79% | -33.23% |
| 11 | +0.0004 | -17.16% | -49.69% |
| 22 | -0.0060 | -40.90% | -35.49% |
| 33 | +0.0364 | -19.73% | -56.05% |
| 42 | +0.0021 | -38.19% | -40.40% |
| 123 | +0.0073 | -22.62% | -45.99% |

| Endpoint | Median | Min | Max | 90% CI |
| --- | --- | --- | --- | --- |
| Δ field | +0.0047 | -0.0060 | +0.0364 | [-0.0019, +0.0218] |
| Δ PDE rel | -21.18% | -40.90% | -17.16% | [-38.19%, -17.79%] |
| Δ u_xx rel | -43.19% | -56.05% | -33.23% | [-51.02%, -35.49%] |

- **D1 differential:** PASS (median Δu_xx -43.19%, 6/6 improve).
- **D2 field non-inferiority:** FAIL (median Δfield +0.0047, CI upper +0.0218).
- **D3 physical not worse:** PASS (median ΔPDE -21.18%).
- **Overall:** NOT ESTABLISHED.

Negative ΔPDE/Δu_xx = improvement; positive Δfield = worse field.
