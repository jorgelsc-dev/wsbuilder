# Cómo contribuir

Gracias por tu interés en wsbuilder. Esta guía explica cómo compilar, probar y
proponer cambios. Al participar aceptas el
[Código de Conducta](CODE_OF_CONDUCT.md).

- Dudas y propuestas abiertas: [Discussions](https://github.com/jorgelsc-dev/wsbuilder/discussions).
- Errores y peticiones concretas: [Issues](https://github.com/jorgelsc-dev/wsbuilder/issues/new/choose).
- Vulnerabilidades: nunca en público; sigue [SECURITY.md](SECURITY.md).

## Requisitos

- Rust estable (`rustup`) y, para comprobar la versión mínima, la toolchain
  1.75 (`rustup toolchain install 1.75`).
- Linux es la plataforma de referencia: algunos módulos usan la libc del
  sistema (`mmap`, `sendfile`, `getifaddrs`, `dlopen`). En macOS la crate
  compila, pero las pruebas bit a bit solo coinciden con la libm de glibc;
  Windows no está soportado.
- `libsqlite3` instalada para las pruebas del ORM (se carga con `dlopen`; por
  ejemplo, `libsqlite3-0` en Debian/Ubuntu).

## Compilar y probar

```bash
cargo build
cargo test --release            # unitarias, integración y doctests
cargo run --release -- --port 8765   # app de demostración
```

Las pruebas de integración abren sockets TCP/UDP reales en `127.0.0.1` y
multicast para mDNS; ejecútalas en un entorno que lo permita.

Si tocas la criptografía, pasa también los vectores de
[Wycheproof](https://github.com/C2SP/wycheproof) (la CI lo hace en cada PR):

```bash
git clone --depth 1 https://github.com/C2SP/wycheproof /tmp/wycheproof
WYCHEPROOF_DIR=/tmp/wycheproof/testvectors_v1 cargo test --release --test wycheproof -- --nocapture
```

## Checks obligatorios

Un PR solo se fusiona si pasan todos estos checks (la CI los ejecuta y el
ruleset de `main` los exige):

```bash
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps
cargo test --release
cargo +1.75 build --all-targets
```

La CI además ejecuta la cobertura (`cargo llvm-cov`) y `cargo publish --dry-run`.
Todo se comprueba en Linux, la única plataforma soportada por la CI.

## Estilo

- `rustfmt` con `max_width = 120` (ver `rustfmt.toml`); ejecuta `cargo fmt`
  antes de cada commit.
- Sin avisos de Clippy ni de rustdoc.
- Comentarios y documentación en español, como el resto del código.
  Documenta cada elemento público.
- Todo bloque `unsafe` lleva un comentario `// SAFETY:` que explique por qué
  es correcto.
- Módulos pequeños y explícitos; imita el código que rodea al cambio.

## Cero dependencias

`[dependencies]` en `Cargo.toml` debe seguir **vacío**: no se aceptan crates
de terceros, ni de runtime ni de desarrollo (`[dev-dependencies]`,
`[build-dependencies]`). Todo se escribe sobre `std` y, cuando no hay otra
forma, sobre la interfaz de la libc del sistema por `extern "C"`. Las
herramientas de terceros solo pueden usarse dentro de GitHub Actions.

## Versión mínima de Rust (MSRV)

La MSRV es **1.75** (`rust-version` en `Cargo.toml`). No uses APIs ni sintaxis
estabilizadas después; el job `MSRV 1.75` lo comprueba. Subir la MSRV es un
cambio que se indica en el título del PR.

## Datos de referencia (`tests/data`)

Varias pruebas comparan resultados bit a bit contra `tests/data/`: vectores
NIST ACVP de ML-KEM y ML-DSA, pesos GGUF/safetensors, tokenizadores y salidas
de los modelos. Estos datos no van en el paquete de crates.io (`exclude` de
`Cargo.toml`).

- No los edites a mano.
- Si un cambio altera los resultados a propósito (por ejemplo, el orden de una
  suma), regenera los datos afectados, explica en el PR por qué cambian y deja
  el diff de datos en un commit aparte.
- Mantenlos pequeños: el directorio debe seguir en unos pocos MB.

## Pull requests

1. Haz un fork o una rama desde `main` actualizada: `feat/…`, `fix/…`,
   `docs/…`, `chore/…`, `refactor/…`, `test/…`, `perf/…`.
2. Un PR, un cambio lógico. Añade pruebas para la ruta de éxito y la de error.
3. Si el cambio afecta a usuarios, explícalo en el título y la descripción
   del PR: las notas de cada versión se generan a partir de esos títulos.
   Si toca el README, actualiza los tres idiomas (`README.md`,
   `README.en.md` y `README.pt.md`).
4. El **título del PR** sigue [Conventional Commits](https://www.conventionalcommits.org/es/v1.0.0/),
   porque los PR se fusionan por squash y el título pasa a ser el commit, y
   ese título decide la siguiente versión:

   ```text
   feat(http2): límite de streams por conexión
   fix(ws): cerrar con 1009 si el mensaje supera el tope
   docs: corregir el ejemplo de RPC
   ```

   Tipos: `feat`, `fix`, `perf`, `refactor`, `docs`, `test`, `build`, `ci`,
   `chore`. Un cambio incompatible añade `!` (`feat!: …`) y lo explica en el
   cuerpo.
5. Rellena la plantilla del PR y resuelve todas las conversaciones de la
   revisión.

## Versiones y publicación

La versión no se escribe en el repositorio: la calcula
`.github/scripts/release_plan.py` a partir del último tag `vX.Y.Z` y de los
títulos de los PR fusionados desde entonces. Solo cuentan los que cambian lo
que se distribuye (`src/`, `examples/`, `Cargo.toml`, `Cargo.lock`,
los `README*.md`, `LICENSE`):

| Título del PR | Salto en 0.x | Salto desde 1.0 |
| --- | --- | --- |
| `fix`, `perf`, `docs`, `refactor`… | parche (0.1.0 → 0.1.1) | parche |
| `feat` | menor (0.1.0 → 0.2.0) | menor |
| `tipo!:` o `BREAKING CHANGE` en el cuerpo | menor (0.1.0 → 0.2.0) | mayor |

Se aplica el salto más alto de los cambios acumulados. Para forzar una
versión (por ejemplo, la 1.0.0), sube `version` en `Cargo.toml`: se usa si es
mayor que la calculada.

Para publicar, el mantenedor:

1. Lanza Actions → Release → Run workflow sobre `main`. El modo `simular`
   muestra la versión y las notas. El modo `borrador` ejecuta los checks y
   crea un borrador del GitHub Release con los binarios.
2. Revisa el borrador en Releases y pulsa **Publish release**: GitHub crea el
   tag y el workflow publica esa versión en crates.io.

## Licencia

Al contribuir aceptas que tu aportación se publique bajo la licencia
[MIT](LICENSE) del proyecto.
