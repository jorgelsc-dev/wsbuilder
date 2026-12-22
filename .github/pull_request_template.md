<!--
El título del PR sigue Conventional Commits (feat:, fix:, docs:, …): al
fusionar por squash se convierte en el mensaje del commit.
-->

## Resumen

<!-- Qué cambia y por qué. Enlaza el issue si existe: "Closes #123". -->

## Tipo de cambio

- [ ] `fix`: corrección de un error
- [ ] `feat`: nueva funcionalidad
- [ ] `perf`: rendimiento
- [ ] `refactor`: sin cambio de comportamiento
- [ ] `docs`: documentación
- [ ] `test`, `build`, `ci` o `chore`
- [ ] Cambio incompatible (`!`): la API pública cambia

## Checklist

- [ ] `cargo fmt --all -- --check`
- [ ] `cargo clippy --all-targets -- -D warnings`
- [ ] `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps`
- [ ] `cargo test --release`
- [ ] `cargo +1.75 build --all-targets`
- [ ] Sin dependencias nuevas: `[dependencies]` sigue vacío
- [ ] Pruebas para la ruta de éxito y la de error
- [ ] Título en Conventional Commits: decide la siguiente versión (`fix` → parche, `feat` → menor, `!` → incompatible)
- [ ] Si cambian `tests/data`, el PR explica por qué
