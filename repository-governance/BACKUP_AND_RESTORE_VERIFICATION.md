# Backup and Restore Verification

- **Primary full bundle:** `AMDE_PRIMARY_FULL_20261225_104654Z.bundle` — SHA-256 `d2bb8985c786a7873599e513e882e3345197f6b9baa23757a067645dee5f09cf`, `git bundle verify` PASS, isolated bare clone `31` refs, `git fsck --full --no-reflogs` (`12,089` objects, `0` errors; 11 dangling PR commits normal).
- **V8 full bundle:** `AMDE_V8_PRE_UNIFICATION_20261225_104654Z.bundle` — SHA-256 `c04182c01dace9376f644a1fae9f9e1c6abeefec00ec4ae78625a5cc67336f82`, `git bundle verify` PASS, isolated bare clone `10` refs, `git fsck --full --no-reflogs` (`670` objects, `0` errors).
- Prior V8 archives (5 version ZIPs + 3 earlier bundles) remain intact offline.
