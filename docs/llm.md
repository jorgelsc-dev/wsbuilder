# Modelos de lenguaje (LLM)

!!! warning "Experimental"
    Los modulos de IA y modelos de lenguaje (`ia`, `ia_lm`, `ia_text`,
    `ia_audio`, `predicts`, `llm`, `ndjson_model`, `weights`, `bpe`, `graph`,
    `graph_convert`) son experimentales: su API y
    sus formatos pueden cambiar entre versiones menores sin periodo de
    transicion, a diferencia del nucleo HTTP/WebSocket. Fija la version
    (`wsbuilder==X.Y.*`) si dependes de ellos y revisa el
    [registro de cambios](changelog.md) al actualizar.

`wsbuilder.llm` permite entrenar, importar, guardar, descargar y ejecutar
modelos de lenguaje. Tambien puede servirlos por HTTP, con un endpoint
compatible con la API de OpenAI. Los modelos se ejecutan con el **motor nativo
de wsbuilder**, escrito en Python puro: no hace falta llama.cpp ni ningun otro
motor externo.

| Pieza | Para que sirve | Dependencias |
| --- | --- | --- |
| `ByteLanguageModel` | Modelo de lenguaje nativo: se entrena, genera texto y se guarda en NDJSON | Ninguna |
| `LanguageModel` + `NativeBackend` | Conversar con un modelo nativo (`chat`, `generate`, streaming) | Ninguna |
| `ModelWriter` / `ModelReader` | Escribir y leer el formato de modelos de wsbuilder: un unico archivo NDJSON con el modelo y sus pesos | Ninguna |
| `open_weights` | Leer pesos en safetensors o GGUF (mmap, sin copiar) | Ninguna |
| `wsbuilder.models` | `import_gguf`, `import_model`, `import_weights` y `.save()`: importar un `.gguf` o un `model.json` + pesos `.ndjson` y guardarlo como `.json` + `.ndjson` | Ninguna |
| `LanguageModel.from_file(ruta, format=)` | Cargar un modelo eligiendo el formato (`gguf`, `graph`, `ndjson`) y el fichero; un `.gguf` corre tal cual, sin convertir | Ninguna |
| `GraphModel` + `convert_to_graph` | Ejecutar un GGUF de Qwen3, Qwen2, Llama, Mistral (7B, Nemo, Small 3), Gemma 1/2/3, Phi-3, Qwen2-MoE, Qwen3-MoE, Mixtral o DeepSeek-R1 destilado, y guardarlo como `model.json` + `weights.ndjson` | Ninguna |
| `ModelStore` | Directorio de modelos: importar, descargar, guardar un GGUF como grafo, ejecutar, exportar, verificar y borrar | Ninguna |
| `download_file` | Descargar un fichero de modelo por HTTPS: reanudable y verificado con SHA-256 | Ninguna |
| `LanguageModel` + `OpenAICompatibleBackend` | Opcional: usar un modelo que ya sirve otro programa por HTTP (API de OpenAI) | Ninguna |
| `install_llm` / `App.enable_llm` | Exponer los modelos por HTTP | Ninguna |

Todo funciona solo con la biblioteca estandar.

## Inicio rapido: entrenar y conversar

```python
from wsbuilder import ByteLanguageModel, LanguageModel

conversaciones = [
    [{"role": "user", "content": "hola"}, {"role": "assistant", "content": "Hola, en que te ayudo?"}],
    [{"role": "user", "content": "precio"}, {"role": "assistant", "content": "El plan cuesta 10 euros."}],
]

modelo = ByteLanguageModel(context=16, embedding=8, hidden=(64,), seed=1)
modelo.fit_chat(conversaciones, epochs=60, learning_rate=0.1, decay=0.97)
modelo.chat("precio", temperature=0)          # "El plan cuesta 10 euros."
modelo.save("bot.ndjson", name="bot")         # modelo + pesos en un NDJSON

bot = LanguageModel.from_file("bot.ndjson", temperature=0.7)
print(bot.chat("hola"))
```

## El motor nativo: `ByteLanguageModel`

Es el modelo de lenguaje propio de wsbuilder (arquitectura `wsbuilder.bytelm`).
Lee los ultimos `context` bytes del texto UTF-8 y predice el siguiente byte con
una red neuronal: un vector por byte (`embedding`), una o varias capas `tanh`
(`hidden`) y un softmax sobre los 256 bytes mas un token de fin de texto.

| Metodo | Uso |
| --- | --- |
| `ByteLanguageModel(context=24, embedding=12, hidden=(96,), seed=None)` | Crea un modelo con pesos aleatorios. |
| `fit(textos, epochs=10, learning_rate=0.05, decay=0.9, progress=None)` | Entrena con textos. Devuelve el historial `{"epoch", "loss", "learning_rate"}`. |
| `fit_chat(conversaciones, ...)` | Entrena con conversaciones `[{"role", "content"}, ...]`. |
| `generate(prompt, **opciones)` / `stream(prompt, **opciones)` | Continua un texto, entero o por partes. |
| `chat(messages, **opciones)` | Responde a una conversacion. |
| `perplexity(texto)` | Mide lo bien que el modelo predice un texto (menos es mejor). |
| `save(ruta, dtype="F32", name=None)` / `ByteLanguageModel.load(ruta)` | Guarda y carga el modelo en NDJSON. |

Opciones de generacion: `max_tokens` (en bytes, 256 por defecto),
`temperature` (`0` elige siempre el byte mas probable), `top_k`, `top_p`,
`repeat_penalty`, `stop` (texto o lista de textos) y `seed`.

- **Formato de chat.** `format_chat(messages)` convierte la conversacion en
  `<|user|>hola\n<|assistant|>`. El modelo aprende ese formato con `fit_chat` y
  la respuesta termina en el token de fin de texto o antes del siguiente
  `\n<|`.
- **Entrenamiento en segundo plano.** `submit_lm_training_task(app.tasks, modelo,
  textos, epochs=...)` entrena en una tarea de `TaskManager`; su `metadata`
  muestra `epoch` y `loss` mientras avanza.
- **Para que sirve.** Es un modelo pequeno pensado para corpus pequenos y
  concretos: respuestas de un asistente, comandos, preguntas frecuentes,
  frases de un dominio. Solo ve los ultimos `context` bytes, asi que no
  mantiene conversaciones largas ni conocimiento general.
- **Rendimiento.** Es Python puro: el coste de entrenar crece con
  `context * embedding * hidden` por cada byte de texto y epoca. Con
  `context=16, embedding=8, hidden=(64,)`, cada byte de entrenamiento tarda
  unos 2-3 ms y generar una respuesta corta, milisegundos. Empieza con
  tamanos pequenos y entrena en una tarea.

## El formato de modelos: NDJSON

wsbuilder usa un solo formato para los modelos y sus pesos: un archivo
**NDJSON** (JSON con un objeto por linea, extension `.ndjson`). Un archivo
GGUF de una arquitectura soportada se ejecuta tal cual y se puede guardar
como modelo de grafo (`model.json` + pesos NDJSON, ver
[Modelos de grafo](#modelos-de-grafo-modeljson)). Los pesos safetensors y GGUF
tambien se pueden leer (ver
[Leer pesos safetensors y GGUF](#leer-pesos-safetensors-y-gguf)).

- **Linea 1, el modelo.** Formato, version, arquitectura, nombre, metadatos
  libres y el numero de tensores que siguen.
- **Lineas siguientes, los pesos.** Un tensor por linea con su nombre, su forma
  (`shape`), su tipo (`dtype`) y sus valores en `data`, en una lista plana y en
  orden por filas.

```text
{"format":"wsbuilder-model","version":1,"architecture":"wsbuilder.dense","name":"xor","metadata":{"loss":"mse","activations":["tanh","sigmoid"]},"tensor_count":4}
{"tensor":"blk.0.weight","shape":[6,2],"dtype":"F64","data":[0.41,-1.2,...]}
{"tensor":"blk.0.bias","shape":[6],"dtype":"F64","data":[0.03,...]}
{"tensor":"blk.1.weight","shape":[1,6],"dtype":"F64","data":[...]}
{"tensor":"blk.1.bias","shape":[1],"dtype":"F64","data":[-0.2]}
```

```python
from wsbuilder import ModelReader, ModelWriter

writer = ModelWriter(architecture="mi-modelo", name="demo")
writer.add_metadata("context_length", 2048)            # cualquier valor JSON
writer.add_tensor("capa.0.weight", [[0.1, 0.2], [0.3, 0.4]], dtype="F32")
writer.add_tensor("capa.0.bias", [0.0, 0.0])
writer.write("demo.ndjson")                            # escritura atomica

with ModelReader("demo.ndjson") as model:
    model.architecture, model.name, model.metadata
    model.summary()                                    # parametros, dtypes, tamano...
    model.tensor("capa.0.weight").shape                # (2, 2)
    model.tensor("capa.0.weight").rows()               # [[0.1, 0.2], [0.3, 0.4]] (redondeado a F32)
```

- **Tipos.** `F64` (exacto), `F32`, `F16` y `BF16` (los valores se redondean a
  esa precision al escribir), `I32` e `I64`, y los bloques ggml `Q8_0`,
  `Q4_0`, `Q4_1`, `Q5_0` y `Q5_1` (32 valores por bloque) y las
  cuantizaciones K `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K` y `Q6_K` (256 valores por
  bloque), con los mismos bytes que en GGUF (solo en base64; la ultima
  dimension debe ser multiplo del bloque). Un lector anterior rechaza los
  tipos nuevos con "unknown dtype". NaN e
  infinito, que JSON no admite, se escriben como `"NaN"`, `"Infinity"` y
  `"-Infinity"`.
- **Tensores compactos (version 2).** Escribir numeros como texto es inviable
  para modelos grandes: `add_tensor(..., encoding="base64")` y
  `add_tensor_bytes(nombre, bytes, shape=, dtype=)` guardan
  `{"tensor", "shape", "dtype", "encoding": "base64", "data": "<base64>"}`, con
  los bytes little-endian (4/3 del tamano binario). `add_tensor_bytes` acepta
  tambien una funcion sin argumentos que devuelve los bytes al escribir, para
  convertir un tensor cada vez. Un archivo solo con listas JSON y tipos de la
  version 1 se sigue escribiendo como version 1; `ModelReader` lee ambos.
- **Decodificar.** `tensor.to_array()` devuelve un `array.array` (`"f"` para
  todos los tipos float y cuantizados); `row_array(i)` y `row_arrays()` leen
  una fila o todas por bloques de ~1 MiB sin cargar el tensor entero.
- **Lectura por partes.** Al abrir, `ModelReader` valida cada linea (nombres,
  tipos, formas y cantidad de valores; en base64, longitud, relleno y
  alfabeto) y recuerda donde empieza cada tensor; `tensor(nombre).values()`
  solo vuelve a leer esa linea. Las lecturas son seguras entre hilos.
- **Entrada no confiable.** Un archivo con lineas que no son JSON, tensores
  repetidos, valores que no cuadran con la forma o un `tensor_count` distinto
  del real se rechaza con `ModelFormatError`.
- **Portable.** Es texto plano: cualquier lenguaje con un parser JSON puede
  leerlo linea a linea, y `head -1 modelo.ndjson` muestra el modelo.

## Modelos de grafo (`model.json`)

Un **modelo de grafo** describe con datos lo que calcula un modelo de lenguaje
decoder, de modo que el motor nativo lo ejecuta sin codigo especifico de cada
arquitectura. Es un directorio con tres archivos:

- `model.json`: el grafo y la configuracion.
- `weights.ndjson`: los tensores en el [formato NDJSON](#el-formato-de-modelos-ndjson)
  (normalmente base64, con los nombres de GGUF: `token_embd.weight`,
  `blk.0.attn_q.weight`...).
- `tokenizer.json`: el tokenizador BPE (formato `tokenizer.json` estandar) o, para los
  GGUF con vocabulario SentencePiece (Gemma, Phi-3, Llama 2, Mistral), el de
  [`SentencePieceTokenizer`](#tokenizador-sentencepiece-gguf).

```python
from wsbuilder import GraphModel, LanguageModel, convert_to_graph

model = GraphModel.load("qwen3-0.6b-q8_0.gguf", max_context=2048)   # el GGUF, tal cual
path = convert_to_graph("qwen3-0.6b-q8_0.gguf", "qwen3-graph")      # o guardado como grafo
model = GraphModel.load(path, max_context=2048)
print(model.chat("Hola", enable_thinking=False, max_tokens=32, temperature=0))

llm = LanguageModel.from_graph("qwen3-graph", temperature=0.6)   # backend GraphBackend
llm.chat_completion([{"role": "user", "content": "Hola"}])        # usage con tokens reales
```

### Guardar un GGUF como grafo

`convert_to_graph(source, out_dir, dtype=None, name=None)` lee un archivo
GGUF y escribe los tres archivos (un GGUF no necesita convertirse:
`GraphModel.load` lo ejecuta tal cual, ver
[Cargar un modelo](#cargar-un-modelo-formato-fichero);
`models.import_gguf(ruta).save(destino)` hace lo mismo que esta funcion).
Arquitecturas GGUF soportadas: `qwen3`, `qwen2`, `llama` (tambien Mistral y
Mixtral), `mistral`, `gemma`, `gemma2`, `gemma3`, `phi3`, `qwen2moe` y
`qwen3moe`; con otra lanza `NotImplementedError` con la lista. Un directorio
lanza `ValueError`. Cada arquitectura es solo una
funcion que construye el JSON del grafo. Tambien se rechaza
(`NotImplementedError`) un modelo con tensores que el grafo no usaria (por
ejemplo biases del MLP) o con un escalado de RoPE no soportado
(dinamico): mejor un error que logits incorrectos. Los tensores de vision de
un GGUF multimodal (prefijos `v.` y `mm.`, como algunos Gemma 3) se
omiten: el grafo solo genera texto.

- Las matrices conservan su tipo si el motor lo lee (`F32`, `F16`, `BF16`,
  `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1` y `Q2_K` a `Q6_K`, copiadas byte a
  byte): un 7B en `Q4_K_M` ocupa unos 4 GB en GGUF y unos 5,4 GB en NDJSON
  (base64), en lugar de 28 GB en `F32`. `Q8_K` pasa a `F32`; los tipos `IQ*`,
  `TQ*` y `MXFP4` lanzan `NotImplementedError`. `dtype="F32"|"F16"|"BF16"`
  convierte las matrices. Normas y biases van siempre en `F32`. Los tensores
  se copian de uno en uno.
- El tokenizador de un GGUF se genera desde sus metadatos:
  `tokenizer.ggml.model == "gpt2"` con `BPETokenizer` (`{"type": "bpe"}`) y
  `"llama"` con `SentencePieceTokenizer` (`{"type": "sentencepiece"}`).
- Gemma: los GGUF guardan las normas con el
  `+1` ya sumado, asi que los grafos no usan `add_unit_offset`; los embeddings
  se multiplican por `sqrt(hidden)` (`embed.scale`), el MLP usa `gelu_tanh` y
  la escala de atencion es la de llama.cpp (`1/sqrt(head_dim)`, o
  `1/sqrt(hidden/heads)` en los 27B). Gemma 2 anade normas tras la atencion y
  el MLP, `logit_softcap` en la atencion y `softcap` en los logits finales, y
  ventana deslizante en las capas pares; Gemma 3 normaliza Q y K por cabeza,
  desliza cinco de cada seis capas (`attention.sliding_window_pattern`) y les
  da su propia base de RoPE (`rope.freq_base_swa` o `rope.local.freq_base`,
  10000 por defecto), con el escalado lineal solo en las capas globales.
- Phi-3: Q/K/V y gate/up fusionados (`split`), RoPE `neox`; los factores
  LongRoPE cortos (`rope_factors_short.weight`) se usan como `freq_factors` y
  `rope.scaling.attn_factor` como `mscale`. Como llama.cpp, no aplica la
  ventana deslizante de Phi-3.
- RoPE: los GGUF de modelos **llama** traen las filas de Q y K (y sus biases)
  permutadas para rotar pares vecinos `(2i, 2i + 1)`: esos grafos usan el
  estilo `interleaved` con los pesos tal cual. Qwen2/Qwen3 y los demas rotan
  los pares `(i, i + d/2)` (estilo `neox`). El escalado `llama3` de Llama 3.1
  llega como `rope_freqs.weight` (divisores por frecuencia). YaRN
  (`rope.scaling.type = "yarn"`) se guarda como
  `scaling: {"type": "yarn", ...}`.
- Mezcla de expertos (GGUF `qwen2moe`, `qwen3moe` y Mixtral, que llega como
  `llama` con `expert_count`): los bloques con router (`ffn_gate_inp`) usan el
  op `moe`; los expertos apilados en tensores 3-D (`ffn_*_exps`) se separan en
  una matriz por experto (`blk.N.ffn_gate_exps.E.weight`) en su cuantizacion;
  los GGUF antiguos de Mixtral, con un tensor por experto, se usan tal cual.
  Como llama.cpp: softmax del router, los `top_k` mejores, renormalizados en
  Qwen3-MoE y Mixtral y no en Qwen2-MoE, cuyo experto compartido se multiplica
  por `sigmoid(ffn_gate_inp_shexp . x)`.
- DeepSeek-R1 destilado (en Qwen2.5 1.5B/7B/14B/32B, Llama 8B/70B o Qwen3 8B):
  la arquitectura es la del modelo base, pero el tokenizador trae
  `<｜User｜>`/`<｜Assistant｜>` y el grafo usa la plantilla `deepseek`. El
  pre-tokenizador `deepseek-r1-qwen` es el de Qwen2, como en llama.cpp.
- Mistral (arquitectura `llama`): la plantilla sale del vocabulario, con las
  reglas de llama.cpp. Con `[SYSTEM_PROMPT]`: `mistral-v7` (Small 3, Large
  2411) o `mistral-v7-tekken`; con el tokenizador Tekken (Nemo):
  `mistral-v3-tekken`; con el token `[INST]`: `mistral-v3` (7B v0.3);
  sin el token pero con `[INST]` en la plantilla Jinja del GGUF (y sin
  `<<SYS>>`, que es Llama 2): `mistral-v1` (7B v0.1/v0.2). El pre-tokenizador
  GGUF `tekken` reproduce la regex de Tekken sin el modulo `regex`.

### El formato `model.json`

```json
{"format": "wsbuilder-graph", "version": 1, "name": "Qwen3-0.6B",
 "architecture": "qwen3",
 "weights": "weights.ndjson",
 "tokenizer": {"type": "bpe", "file": "tokenizer.json"},
 "chat_template": "qwen3",
 "config": {"context_length": 40960, "bos_token_id": null, "add_bos_token": false,
            "eos_token_ids": [151645, 151643]},
 "generation": {"temperature": 0.6, "top_k": 20, "top_p": 0.95},
 "graph": {
   "embed": {"weight": "token_embd.weight"},
   "blocks": {"count": 28, "ops": [
     {"op": "rms_norm", "in": ["x"], "out": "h", "weight": "blk.{i}.attn_norm.weight", "eps": 1e-6},
     {"op": "linear", "in": ["h"], "out": "q", "weight": "blk.{i}.attn_q.weight"},
     "...",
     {"op": "add", "in": ["x", "m"], "out": "x"}]},
   "head": {"ops": [
     {"op": "rms_norm", "in": ["x"], "out": "x", "weight": "output_norm.weight", "eps": 1e-6},
     {"op": "linear", "in": ["x"], "out": "logits", "weight": "token_embd.weight"}]}}}
```

- `weights` y `tokenizer.file` son rutas relativas a `model.json`; una ruta
  absoluta o con `..` (o un enlace que salga del directorio) se rechaza.
- `tokenizer.type`: `"bpe"` o `"sentencepiece"`.
- `chat_template`: `"qwen3"` (con `enable_thinking`), `"chatml"` (Qwen2),
  `"llama3"`, `"gemma"` (`<start_of_turn>user`/`model`; el mensaje de sistema
  abre el primer turno de usuario, como en Gemma 3), `"phi3"`
  (`<|user|>`/`<|assistant|>`/`<|end|>`), `"deepseek"` (DeepSeek-R1:
  `{sistema}<｜User｜>...<｜Assistant｜>...<｜end▁of▁sentence｜>`; quita el
  razonamiento hasta `</think>` de los turnos anteriores del asistente y, con
  `enable_thinking=False`, anade un bloque `<think>` vacio), `"mistral-v1"`,
  `"mistral-v3"`, `"mistral-v3-tekken"`, `"mistral-v7"`, `"mistral-v7-tekken"`
  (`[INST]...[/INST]`, como las plantillas de llama.cpp; las v7 con
  `[SYSTEM_PROMPT]...[/SYSTEM_PROMPT]`, las v1/v3 ponen el sistema al principio
  del turno de usuario) o `null` (solo `generate`). El texto de los mensajes nunca se
  convierte en tokens de control. Las plantillas son las basicas: no anaden el
  mensaje de sistema por defecto de Qwen2.5 ni la fecha de corte de Llama 3.1.
- `config.eos_token_ids`, junto con `<|im_end|>`/`<|endoftext|>` (Qwen),
  `<|eot_id|>`/`<|eom_id|>`/`<|end_of_text|>` (Llama 3), `<end_of_turn>`/`<eos>`
  (Gemma), `<|end|>`/`<|endoftext|>` (Phi-3), `<｜end▁of▁sentence｜>`
  (DeepSeek) o `</s>` (Mistral), detiene la generacion. `add_bos_token` antepone `bos_token_id` al prompt.
- `generation` fija las opciones por defecto (`max_tokens`, `temperature`,
  `top_k`, `top_p`, `repeat_penalty`).
- El grafo se ejecuta una vez por token con cache de claves y valores. `embed`
  busca la fila del token (opcionalmente multiplicada por `scale`) en el valor
  `x`; las `ops` de `blocks` se ejecutan `count` veces con `{i}` sustituido en
  los nombres de tensor por el numero de bloque (sustitucion literal, no
  `str.format`) y deben dejar el flujo residual en `x`; las de `head` parten de
  `x` y deben producir `logits`. Una op de bloque con `"layers": [numeros de
  bloque]` solo se ejecuta en esos bloques (las capas con ventana deslizante
  de Gemma 2/3 y su RoPE local); fuera de `blocks` se rechaza.
- Al cargar se valida todo antes de ejecutar: op o atributo desconocido,
  tensor ausente, forma que no encaja, valor usado antes de definirse, tamanos
  incompatibles o claves desconocidas lanzan `GraphFormatError`.

Ops de la version 1 (`GRAPH_OPS`); cada una es
`{"op", "in": [valores], "out": valor, ...atributos}` y trabaja con vectores:

| Op | Entradas | Atributos | Calcula |
| --- | --- | --- | --- |
| `rms_norm` | 1 | `weight`, `eps` (1e-6), `add_unit_offset` (Gemma: `1 + w`) | RMSNorm |
| `layer_norm` | 1 | `weight`, `bias` opcional, `eps` (1e-5) | LayerNorm |
| `linear` | 1 | `weight` `[salidas, entradas]`, `bias` opcional | `W x + b` |
| `add`, `mul` | 2 | | Suma y producto elemento a elemento |
| `scale` | 1 | `value` | `x * value` |
| `silu`, `gelu`, `gelu_tanh`, `relu` | 1 | | Activaciones |
| `split` | 1 | `sizes`; `out` es una lista | Parte un vector (QKV o gate/up fusionados, Phi-3) |
| `head_rms_norm` | 1 | `weight` `[head_dim]`, `head_dim`, `eps`, `add_unit_offset` | RMSNorm por cabeza (Q/K de Qwen3) |
| `rope` | 1 | `head_dim`, `style` (`neox`/`interleaved`), `theta`, `rotary_dim` (parcial), `scaling` (`null`, `{"type": "linear", "factor"}` o `{"type": "yarn", "factor", "original_context", "beta_fast" (32), "beta_slow" (1), "ext_factor" (1), "attn_factor" (1)}` como `rope_yarn` de llama.cpp), `freq_factors` (tensor), `mscale` (multiplica cosenos y senos) | Rotary embeddings en la posicion del token |
| `attention` | 3 (q, k, v) | `heads`, `kv_heads` (GQA), `head_dim`, `scale` (`1/sqrt(head_dim)`), `sliding_window`, `logit_softcap` | Atencion causal con la cache KV |
| `softcap` | 1 | `cap` | `tanh(x / cap) * cap` (logits finales de Gemma 2) |
| `moe` | 1 | `router` `[experts, entradas]`, `experts`, `top_k`, `gate`/`up`/`down` (nombres con `{e}`, el numero de experto), `act` (`silu`/`gelu`), `gating` (`softmax`/`sigmoid`), `norm_topk`, `weights_scale` (1), `router_bias` (solo elige, DeepSeek-V3), `shared_gate`/`shared_up`/`shared_down` y `shared_gate_inp` opcionales | Mezcla de expertos: suma de `peso * down(act(gate(x)) * up(x))` de los `top_k` expertos elegidos, mas el experto compartido |

Cualquier arquitectura expresable con estas ops funciona sin tocar el motor;
otras (atencion latente multi-cabeza de DeepSeek-V2/V3, atencion con estado,
normas distintas) necesitan ops nuevas. `experts` admite hasta 1024
(`MAX_EXPERTS`).

### Importar y guardar: `wsbuilder.models`

```python
from wsbuilder import models

modelo = models.import_gguf("/modelos/qwen3-8b-q4_k_m.gguf")   # un .gguf
print(modelo.chat([{"role": "user", "content": "hola"}]))
modelo.save("/modelos/qwen3-8b")     # qwen3-8b.json + qwen3-8b.ndjson + qwen3-8b.tokenizer.json

modelo = models.import_model("/modelos/qwen3-8b.json")           # pesos: los que nombra el .json
modelo = models.import_model("/modelos/qwen3-8b.json",
                             weights="/modelos/otros-pesos.ndjson")
modelo.import_weights("/modelos/mas-pesos.ndjson")               # cambia los pesos
pesos = models.import_weights("/modelos/qwen3-8b.ndjson")        # un ModelReader
```

- `import_gguf(ruta)`: el grafo sale de los metadatos del GGUF y los tensores
  se quedan en el archivo mapeado hasta que el modelo se usa o se guarda.
- `import_model(ruta_json, weights=None)`: un `model.json` (o su directorio)
  con sus pesos NDJSON (ruta o lector de `import_weights`); por defecto los
  que indica su campo `weights`. Si faltan tensores del grafo, `GraphFormatError`.
- `modelo.save(ruta)` escribe `<ruta>.json` (el grafo), `<ruta>.ndjson` (los
  pesos, en su dtype: los bloques cuantizados se copian byte a byte) y
  `<ruta>.tokenizer.json`, de forma atomica y tensor a tensor, asi que un
  modelo mas grande que la RAM tambien se guarda; `ruta` puede acabar en
  `.json` o `.ndjson`. Devuelve la ruta del `.json`, que `import_model` lee de
  vuelta (tambien `LanguageModel.from_file(ruta, format="graph")`,
  `GraphModel.load` y `ModelStore.import_file`).
- Guardar y volver a importar da el mismo modelo: mismos tensores (byte a
  byte), mismo tokenizador y misma plantilla de chat, asi que las respuestas
  con `temperature=0` son identicas a las del `.gguf` original.
- `chat`, `generate`, `stream` y `stream_chat` ejecutan el modelo; las matrices
  se cargan la primera vez (`modelo.graph(accel=..., max_context=...)` elige
  como). `close()` o `with` liberan el archivo.

### Cargar un modelo: formato + fichero

Eliges el formato, das el fichero y se carga. Un `.gguf` se ejecuta tal cual:
el grafo sale de sus metadatos y las matrices se leen del propio archivo (con
`mmap`) en su cuantizacion, sin paso de conversion ni archivos nuevos.

```python
from wsbuilder import LanguageModel, ModelStore

model = LanguageModel.from_file("/modelos/qwen3-8b-q4_k_m.gguf", format="gguf")
print(model.chat([{"role": "user", "content": "Cuanto es 17 * 23?"}], max_tokens=512))

# O dentro del almacen:
store = ModelStore()
record = store.import_file("/modelos/deepseek-r1-qwen-7b-q4_k_m.gguf", format="gguf")
model = store.load(record.id)
```

| `format` | Fichero | Como corre |
| --- | --- | --- |
| `"gguf"` | Un archivo `.gguf` | Directo con el motor de grafos (`GraphModel.load` lo reconoce por su firma `GGUF`) |
| `"graph"` | `model.json`, su directorio o el `.json` que escribe `Model.save` | Motor de grafos |
| `"ndjson"` | Un modelo `wsbuilder.bytelm` | Motor nativo |
| `None` | Cualquiera de los anteriores | Se detecta |

- Un fichero de otro formato que el indicado, o un formato desconocido, lanza
  `ValueError`. `store.import_file(ruta, format=...)` y `POST /api/llm/import`
  con `{"path", "format"}` hacen la misma comprobacion.
- `accel` y `max_context` se pasan a `GraphModel`; el resto son opciones de
  generacion por defecto (`temperature`, `max_tokens`...).
- Un safetensors suelto no trae configuracion ni tokenizador y no se puede
  ejecutar (`NotImplementedError`).
- Las cuantizaciones habituales (`Q4_K_M`: `Q4_K` y `Q6_K`, a veces
  `Q5_0`/`Q8_0`) se ejecutan sin descuantizar. Con temperatura 0 el resultado
  coincide con el calculo exacto de los pesos; llama.cpp cuantiza ademas las
  activaciones (`Q8_K`) en sus productos, asi que sus logits difieren un poco y,
  cuando dos tokens estan casi empatados, la eleccion greedy puede diferir.

### Que modelos funcionan

| Familia | Arquitectura GGUF | Estado |
| --- | --- | --- |
| Qwen3, Qwen2.5, Qwen2.5-Coder, QwQ | `qwen3` / `qwen2` | Funciona |
| Qwen3-30B-A3B, Qwen3-235B-A22B | `qwen3moe` | Funciona (op `moe`) |
| Qwen2-57B-A14B, Qwen1.5-MoE | `qwen2moe` | Funciona (op `moe`, experto compartido) |
| DeepSeek-R1 destilado (Qwen 1.5B/7B/14B/32B, Llama 8B/70B, R1-0528 Qwen3 8B) | `qwen2` / `llama` / `qwen3` | Funciona, plantilla `deepseek` con `<think>` |
| Mixtral 8x7B, 8x22B | `llama` con expertos | Funciona (op `moe`) |
| Llama 2/3, Mistral 7B, Gemma 1/2/3, Phi-3 | varias | Funciona (Mistral con plantilla `mistral-v1`/`v3`) |
| DeepSeek-V2, V2.5, Coder-V2, V3, R1 671B | `deepseek2` (atencion latente MLA + MoE) | Aun no: `NotImplementedError` |
| Mistral Nemo, Mistral Small 3 | `llama`, tokenizador `tekken` | Funciona (plantilla `mistral-v3-tekken`/`mistral-v7-tekken`) |
| Cuantizaciones `IQ*`, `TQ*`, `MXFP4` | | Aun no: `NotImplementedError` |

Tamano y velocidad: el motor corre en CPU. Con `native`, las matrices ocupan
en RAM lo mismo que en el GGUF (un 7B en `Q4_K_M`: ~4,7 GB; Qwen3-30B-A3B:
~19 GB) y cada token recorre los parametros activos: un 7B denso tarda del
orden de segundos por token y un MoE como Qwen3-30B-A3B (3B activos) va mas
rapido que un denso de su tamano.

### Ejecutar

`GraphModel.load(path, max_context=None, accel=None, fuse=True, fast=None)` acepta
`model.json` o su directorio; `accel` elige el backend de calculo (ver
[Aceleracion](#aceleracion)), `fuse` la fusion de matrices al cargar y
`fast=True` el [modo rapido int8](#modo-rapido-int8), desactivado por defecto.
`max_context` (por defecto el menor de `config.context_length` y 4096) limita
prompt + respuesta; un prompt mas largo lanza `ValueError` y la generacion se
detiene con `finish_reason="length"` al llegar al limite.

- `forward(token_id, position, cache)` devuelve los logits; `new_cache()` crea
  la cache de una secuencia y `position` debe ser `cache.length`.
- `generate`/`stream(prompt, **opciones)` continuan un texto o una lista de
  ids; `chat`/`stream_chat(messages, enable_thinking=True, system=None,
  **opciones)` usan la plantilla. Opciones: `max_tokens` (tokens reales),
  `temperature` (0 = greedy), `top_k`, `top_p`, `repeat_penalty` (como
  llama.cpp: divide los logits positivos de los ultimos 64 tokens y
  multiplica los negativos), `stop` y `seed`.
- `generate` respeta los tokens de control escritos en el prompt (es la API de
  completado en crudo): si lo expones por HTTP a usuarios
  no confiables, usa `chat`.
- `GraphBackend(model, **defaults)` tiene la interfaz de los demas backends
  (`complete`, `chat`, `close`; `usage` cuenta tokens) y
  `LanguageModel.from_graph(path)` lo envuelve. Las filas de logits que el
  tokenizador no sabe decodificar (relleno del vocabulario) nunca se eligen.
- `ModelStore` guarda y ejecuta modelos de grafo: `store.convert()` (un GGUF)
  y `store.import_graph()` los registran y
  `store.load(id)` los ejecuta (ver [Modelos de grafo en el
  almacen](#modelos-de-grafo-en-el-almacen)). Un GGUF del almacen se ejecuta tal
  cual; un safetensors suelto lanza `NotImplementedError`.

### Reutilizar la cache entre turnos

En un chat, el system prompt y el historial se repiten en cada turno. Con
`cache=` (una `new_cache()` del mismo modelo) `generate`, `stream`, `chat` y
`stream_chat` reutilizan las posiciones en las que el prompt empieza igual que
lo que ya hay en la cache y solo calculan el resto:

```python
from wsbuilder.graph import GraphModel

model = GraphModel.load("qwen3/model.json")
cache = model.new_cache()              # una cache por conversacion
messages = [{"role": "user", "content": "Hola"}]
answer = model.chat(messages, system="Responde breve", cache=cache)
messages += [{"role": "assistant", "content": answer},
             {"role": "user", "content": "Y en una frase?"}]
model.chat(messages, system="Responde breve", cache=cache)  # system + turno 1 ya estan
```

- Las claves y valores de una posicion solo dependen de los tokens anteriores,
  asi que el resultado es identico bit a bit a procesar el prompt desde cero
  (tambien con `temperature > 0` y `seed`).
- `GraphCache.tokens` guarda los ids de cada posicion (`len(tokens) ==
  length`), `common_prefix(ids)` cuenta los que coinciden y `truncate(n)`
  descarta las posiciones `>= n`. Si el prompt diverge, la cache se recorta en
  ese punto; el ultimo token del prompt siempre se calcula (sus logits eligen
  el primer token de la respuesta). Al terminar, la cache guarda el prompt y la
  respuesta salvo su ultimo token, para el turno siguiente.
- Los tokens reutilizados no cambian el limite: prompt + respuesta siguen sin
  superar `max_context`.
- Una cache pertenece a una conversacion y a un modelo: la de otro modelo, o
  con otras capas de atencion, lanza `ValueError` (otro objeto, `TypeError`).
  No es segura entre hilos: no la uses desde dos hilos a la vez.
- Si un paso falla a mitad (token invalido, error del backend) o cierras el
  generador antes de terminar, la cache queda coherente con `tokens` y se
  puede seguir usando. Un prompt con ids invalidos no la toca.
- `GraphBackend` y `LanguageModel.from_graph(...).chat(messages, cache=...)`
  pasan `cache` al modelo; `model._pieces(..., cache=)` deja en
  `state["cached_tokens"]` cuantos tokens se reutilizaron.

`python benchmarks/graph_llm.py MODELO [--accel native] [--decode 16]
[--turns 2] [--max-context N] [--system-repeat N] [--json out.json]` mide la
carga, el prefill, el
primer token y la decodificacion de un chat fijo en espanol, y con `--turns 2`
o mas el primer token de los turnos siguientes con `cache=` frente a desde cero.
`--src RUTA` elige el codigo de wsbuilder que se mide (por defecto el `src`
junto al script); con el `src` de otro checkout se mide el "antes".
`--system-repeat N` repite el system prompt para medir prompts largos.

### Aceleracion

Los productos matriz-vector y la atencion se ejecutan en un *backend* de
`wsbuilder.accel`, todo codigo de wsbuilder sin bibliotecas de terceros (ni
numpy ni BLAS). El acelerador es generico: sirve para cualquier modelo de grafo
(`model.json` + `weights.ndjson`), sin rutas por arquitectura.

| Backend | Como funciona | Cuando |
| --- | --- | --- |
| `native` | `_accel_kernels.c` (incluido en el paquete) compilado al vuelo con el compilador del sistema y llamado con `ctypes`; un pool de hilos en C reparte bloques de filas de las matrices grandes y de la atencion (`ctypes` suelta el GIL) | por defecto si hay compilador |
| `process` | pool de procesos con las matrices grandes en `multiprocessing.shared_memory`; cada proceso calcula un rango de filas con el bucle de Python | solo si se pide |
| `python` | `sum(map(operator.mul, fila, x))` por fila: la referencia | sin compilador, o si se pide |

```python
model = GraphModel.load("qwen3-graph")               # accel="auto"
model.accel_name                                      # "native", "process" o "python"
model = GraphModel.load("qwen3-graph", accel="python")
llm = LanguageModel.from_graph("qwen3-graph", accel="native")

from wsbuilder import accel
accel.describe()        # compilador, directorio de cache, biblioteca ya compilada
backend = accel.NativeAccel(threads=4)   # o ProcessAccel(workers=4), PythonAccel()
model = GraphModel.load("qwen3-graph", accel=backend)  # el llamador cierra backend
```

- **Seleccion**: `accel=` o la variable `WSBUILDER_ACCEL`
  (`auto|native|process|python`). `auto` usa `native` si compila y carga; si
  no, registra un aviso con `wsbuilder.logs` y usa `python`. Pedir `native`
  explicitamente sin compilador lanza `AccelError`. `process` nunca se elige
  solo: con `spawn`/`forkserver` (por defecto `forkserver` en POSIX) cada
  proceso trabajador vuelve a importar el script principal, que debe proteger
  su trabajo con `if __name__ == "__main__":`, como cualquier codigo de
  `multiprocessing`. Si los trabajadores no arrancan, calcula en el proceso
  principal y avisa.
- **Resultados**: `process` da exactamente los mismos numeros que `python`.
  `native` convierte cada peso al mismo valor float que los decodificadores de
  Python y acumula en `double`, pero suma en otro orden (ocho sumas parciales
  por fila): los logits difieren en el redondeo (~1e-14 relativo en las
  pruebas), y la generacion greedy de las pruebas coincide.
- **Ops elementales en C**: con `native`, `rms_norm`, `head_rms_norm`, `silu`,
  `mul`, `add`, `scale`, `rope`, `silu` seguido de `mul` (SwiGLU, una sola op
  cuando el valor intermedio no se usa despues) y el argmax de la generacion
  greedy tambien van en C (`accel.VECTOR_OPS`), y los vectores pasan de un
  kernel a otro como `array("d")` sin copias. Cada op repite el codigo Python
  operacion a operacion (mismo orden, `exp`/`sqrt` de la misma libm y las
  sumas como el `sum()` de la version de Python en uso: compensada desde la
  3.12), asi que los resultados son **identicos bit a bit** a los de las ops en
  Python. Al crear el backend se comprueba cada op contra su version Python con
  vectores aleatorios y casos limite; la que no coincida se queda en Python
  (aviso en `wsbuilder.logs`). `backend.vector_ops` lista las que van en C y
  `NativeAccel(vector_ops=False)` las deja todas en Python.
- **Fusion de matrices**: al cargar, las ops `linear` seguidas que leen el
  mismo valor (Q/K/V, gate/up) se apilan por filas en una sola matriz y corren
  como un unico `matvec`/`matmul`: menos llamadas al backend y menos
  sincronizaciones de hilos. La deteccion es generica (sin codigo por
  arquitectura) y solo se fusionan ops con las mismas `layers`, matrices del
  mismo dtype, codificacion y ancho, todas con bias o ninguna, y tensores que
  ninguna otra op usa (embeddings atados y matrices compartidas quedan
  aparte); una op que reescribe su entrada corta el grupo. Cada fila da los
  mismos doubles que sola, asi que logits y cache KV son **identicos bit a
  bit**; las partes no se guardan por separado (sin memoria extra).
  `model.fused_linears` cuenta los grupos y `GraphModel.load(..., fuse=False)`
  la desactiva.
- **GGUF sin copias**: al ejecutar un `.gguf` con `native`, las matrices se
  multiplican directamente desde el archivo mapeado con `mmap` (zero-copy):
  la carga no copia nada (Qwen3-4B Q4_K_M: ~0,4 s con el archivo en la cache
  del sistema, frente a ~1 s copiando) y la RAM no se duplica (el modelo ocupa
  solo la cache de paginas del archivo, compartida entre procesos que abren el
  mismo `.gguf`). Una matriz fusionada usa cada tensor donde esta (una parte
  por tensor). Tras cargar, un hilo lee el archivo en orden para llenar la
  cache, asi el primer token no paga los fallos de pagina uno a uno; se omite
  si el modelo ocupa mas de la mitad de la RAM. Los resultados son los mismos
  bytes y los mismos logits. `model.mapped_bytes` indica cuantos bytes se usan
  en sitio. Mientras el modelo este cargado, no modifiques el `.gguf` en sitio
  (truncarlo haria fallar el proceso); reemplazarlo con un archivo nuevo
  (`mv`) es seguro. `model.json` + `weights.ndjson` y los backends `python` y
  `process` siguen copiando.
- **Memoria**: `native` guarda cada matriz en un unico buffer con el dtype del
  archivo (F32, F64, F16, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1 o Q2_K a Q6_K)
  y la multiplica directamente: Q4_K ocupa ~0,56 bytes por parametro, Q6_K
  ~0,82, Q8_0 ~1,06 y BF16/F16 2, en lugar de los 4 bytes
  de float32 de `python` y `process`. La cache KV es un `array("d")` contiguo
  por cabeza KV.
- `GraphModel.close()` libera matrices, hilos, procesos y memoria compartida
  (tambien al recolectar un `ProcessAccel` sin cerrar o al salir del
  interprete); un backend pasado por el llamador queda abierto.

**Compilacion y cache.** El compilador sale de `$CC`, del que se uso para
compilar Python (`sysconfig`), o de `cc`, `gcc` o `clang`, y se ejecuta sin
shell, con lista de argumentos, tiempo limite y flags `-O3 -ffp-contract=off
-fPIC -shared -pthread`: sin `-march=native` (la cache se puede copiar a otra CPU), sin
`-ffast-math` ni FMA (cambiarian los resultados segun la plataforma).

**SIMD.** Con GCC 5 o posterior o Clang en x86-64, el mismo `.c` trae variantes AVX2 de los
productos (atributos `target`, sin FMA), y la biblioteca las elige al cargarse
si la CPU y el sistema soportan AVX2 y F16C; en otras CPUs o compiladores usa
el codigo escalar. Las variantes AVX2 hacen las mismas operaciones float y
double en el mismo orden (las ocho sumas parciales son los carriles de dos
registros de 4 doubles), asi que los resultados son identicos bit a bit a los
escalares. Un producto matriz-vector Q8_0, Q4_K o Q6_K va 3-4 veces mas rapido
en un nucleo, y Qwen3-0.6B Q8_0 decodifica unas 3 veces mas rapido con un hilo
(de 2,3 a 7,3 tokens/s en un i7-1355U); con todos los hilos la mejora es menor
(limitada por la memoria). Los K-quants (Q2_K a Q6_K) tienen ademas una
variante de 128 bits para los nucleos pequenos (los E-cores de Intel parten en
dos cada operacion de 256 bits): cada hilo usa la del nucleo en el que corre
(CPUID 0x1A) y las dos dan los mismos bits.
Para forzar el codigo escalar: `NativeAccel(simd="none")` o
`WSBUILDER_ACCEL_SIMD=none` (`auto` por defecto). Pedir `avx2` donde no esta
disponible lanza `AccelError`; con `accel="auto"` eso hace caer al backend
`python` con un aviso, no al `native` escalar, asi que en esas CPUs deja
`auto`. `backend.describe()["simd"]` indica el nivel activo.

#### Modo rapido int8

Opcional y **desactivado por defecto**: `GraphModel.load(path, fast=True)`
(tambien `LanguageModel.from_file/from_graph(..., fast=True)`,
`store.load(id, fast=True)`, `NativeAccel(fast=True)` o
`create_backend("native", fast=True)`), o la variable `WSBUILDER_ACCEL_FAST=1`
cuando no se pasa `fast`. Multiplica las matrices cuantizadas por bloques
como llama.cpp: cada vector de entrada se cuantiza una vez por producto a
int8 por bloques (32 valores, escala `amax/127`, para Q8_0, Q4_0, Q4_1, Q5_0 y
Q5_1; 256 valores para Q2_K..Q6_K), los pesos se desempaquetan a enteros y
los productos son sumas enteras (exactas) que solo al final se multiplican
por las escalas de los bloques, en double. En AVX2 usa
`_mm256_maddubs_epi16`/`_mm256_madd_epi16`.

- **Que rompe:** los logits ya no son identicos bit a bit a los del backend
  `python` ni a los del modo exacto: cada producto tiene un error relativo de
  ~1e-3 respecto a `sum |w x|` (la cuantizacion de la entrada), del orden del
  de llama.cpp. El texto greedy puede separarse del exacto tras unos tokens.
- **Que conserva:** los resultados no dependen del numero de hilos ni del
  nivel SIMD (escalar y AVX2 dan los mismos doubles: la parte entera es exacta
  y la combinacion con las escalas sigue el mismo orden), y el prefill por
  lotes da los mismos logits que token a token. Las matrices F32, F16, BF16 y
  F64 siguen exactas.
- **Donde:** solo el backend `native`. `accel="python"` o `"process"` con
  `fast=True` lanzan `ValueError`; `auto` que cae a `python` corre exacto
  (`model.fast` es `False`). Con un backend ya creado, `fast` debe ser `None`
  o igual al suyo. `model.fast` y `backend.describe()["fast"]` dicen si esta
  activo. Una entrada no finita da `NaN` en las filas cuantizadas.

Cifras (Intel i7-1355U, 12 hilos, AVX2, `benchmarks/graph_llm.py --fast`,
ejecuciones exacta y rapida intercaladas, carga media por debajo de 1,5 al
empezar cada una; rangos de 2-3 rondas):

| Modelo | Modo | Prompt (tokens/s) | Generacion (tokens/s) | Primer token |
| --- | --- | --- | --- | --- |
| Qwen3-4B Q4_K_M | exacto | 5,8-6,2 | 2,0-2,2 | 37-40 s |
| Qwen3-4B Q4_K_M | rapido | 15,3-16,6 | 4,3-5,3 | 14-15 s |
| Qwen3-0.6B Q8_0 | exacto | 74-85 | 26-28 | 2,7-3,1 s |
| Qwen3-0.6B Q8_0 | rapido | 78-90 | 20-24 | 2,6-3,0 s |

Con K-quants el modo rapido multiplica la velocidad por 2-2,7: el producto
exacto decodifica cada peso a float y el entero no (un matvec Q4_K de
9728x2560 pasa de ~22 a ~42 GMAC/s con 12 hilos). Con Q8_0 la generacion
ya esta limitada por el ancho de banda de memoria (~30 GB/s): los productos
tardan ~20 % menos, pero el tiempo por token queda dentro del ruido de la
maquina, y en estas rondas fue algo peor. Para Q8_0 no compensa salvo en
el prompt. En CPUs sin AVX2 el modo rapido acelera la generacion (matvec)
pero no el prompt: el matmul entero escalar es mas lento que el exacto.

Calidad: la perplejidad de un texto fijo en espanol cambia de 21,04 a 20,85
(0.6B, 160 tokens) y de 17,10 a 17,19 (4B, 96 tokens). El token mas probable
coincide con el del modo exacto en 154 de 159 posiciones (0.6B) y en 93 de 95
(4B). En greedy, el 4B da los mismos 8 tokens. El 0.6B coincide en los
primeros 15 de 32 y despues reformula con sentido ("...si la latencia esta
causada por la conexion fria" frente a "...si la conexion esta fria").

La biblioteca se guarda en `$WSBUILDER_CACHE/accel` (por defecto
`~/.cache/wsbuilder/accel`):

- El directorio y los padres que falten se crean con modo 0700. Se rechaza si
  es un enlace simbolico, no es del usuario o lo pueden escribir otros, o si un
  directorio superior es de otro usuario (salvo root) o escribible por otros sin
  el bit *sticky*. En ese caso `auto` usa `python`; elige otro directorio con
  `WSBUILDER_CACHE`.
- El nombre del archivo es el SHA-256 del fuente C, la plataforma, la version
  de Python y el comando del compilador; un archivo `.json` al lado guarda el
  SHA-256 de la biblioteca construida. Una biblioteca cuyo `.json` o cuyos
  bytes no coinciden se recompila y nunca se carga.
- Un candado de archivo (`flock`) serializa comprobacion, compilacion y carga
  entre procesos; la compilacion se mueve a su sitio con `os.replace` y se
  vuelve a verificar antes de cargarla.
- Las bibliotecas de versiones anteriores se quedan en el directorio: borralo
  cuando quieras, se reconstruye al primer uso (~1 s).
- El paquete sigue siendo una rueda pura (`py3-none-any`): el `.c` va como
  dato del paquete, sin extensiones compiladas al instalar.

**Cifras medidas** (Intel i7-1355U, 12 hilos, Python 3.14, con ruido de otros
procesos: rangos de varias ejecuciones; las tres primeras filas de `native`
son anteriores a los kernels AVX2 y al pool en C, y las dos ultimas, con
AVX2, comparan el reparto anterior en un `ThreadPoolExecutor` de Python con
el pool en C). Matrices de Qwen3-0.6B: una capa
(q, k, v, o, gate, up y down: 15,7·10^6 multiplicaciones-suma) y la cabeza de
salida (151936x1024 = 155,6·10^6):

| Backend | Capa (solo matrices) | Cabeza | Matrices por token (28 capas + cabeza) |
| --- | --- | --- | --- |
| `python` | 197-293 ms (0,05-0,08 GMAC/s) | 2,0-2,6 s | 7,5-10,8 s |
| `process` (12 procesos) | 43-53 ms (0,3-0,36 GMAC/s) | 0,42-0,44 s | 1,6-1,9 s |
| `native`, 1 hilo, F32 | 6,7-6,9 ms (2,3 GMAC/s) | 69-71 ms | 0,26 s |
| `native`, 12 hilos, F32 | 1,9-2,8 ms (5,6-8,3 GMAC/s) | 18 ms (8,7 GMAC/s) | 0,07-0,10 s |
| `native`, 12 hilos, Q8_0 | 2,4-2,6 ms (6-6,5 GMAC/s) | 16 ms (9,9 GMAC/s) | 0,08-0,09 s |
| `native` AVX2, 12 hilos, Q8_0, `ThreadPoolExecutor` | 1,8-3,5 ms (4,5-8,5 GMAC/s) | 7,3-9,5 ms (16-21 GMAC/s) | 0,06-0,11 s |
| `native` AVX2, 12 hilos, Q8_0, pool en C | 0,59-0,61 ms (26 GMAC/s) | 5,9-6,2 ms (25-27 GMAC/s) | 0,023 s |

Un bloque completo del tamano de Qwen3-0.6B (normas, RoPE, atencion y
residuales incluidos, que siguen en Python salvo la atencion) tarda 4-6 ms con
`native` entre 16 y 256 tokens de contexto, de modo que Qwen3-0.6B queda en
**~0,13-0,2 s por token** (5-7 tokens/s); con `process` unos 2-4 s y con
`python` unos 8-10 s. El prompt se procesa por lotes de `PREFILL_BATCH` (32)
tokens: cada `linear` hace un `matmul` que lee y decodifica cada fila una vez
para todo el lote, con los mismos resultados bit a bit que token a token
(Qwen3-0.6B Q8_0: de ~5 a ~13 tokens de prompt/s; Qwen3-4B Q4_K_M: de ~0,5 a
~1,6); el resto de ops corre por token. Con las ops elementales en C,
Qwen3-0.6B Q8_0 pasa de ~12,5 a ~25 tokens de prompt/s y de ~3,1 a ~3,6
tokens/s al generar (`benchmarks/graph_llm.py`, carga media ~5 por otros
procesos); el tiempo por token fuera de las matrices baja de ~66 a ~21 ms.
La atencion tambien va por lotes: en el prefill cada capa anade las K/V de
todo el lote a la cache y atiende las queries del lote en una sola llamada C
(`attend_batch`, mascara causal: cada query ve hasta su posicion, con ventana
deslizante y softcap); al generar, todas las cabezas de un token van en una
llamada. Cada par (query, cabeza KV) usa el mismo kernel que antes, asi que
los resultados son identicos bit a bit, y los pares se reparten entre hilos
como las filas de un producto (ver abajo). Qwen3-0.6B Q8_0 con carga media
6-9: prompt de 742 tokens de ~14 a ~24 tokens/s y generacion a ~770 de
contexto de ~2,9 a ~4,1 tokens/s; con el prompt de 229 tokens, de ~19 a ~22
tokens/s de prompt.

**Hilos de `native`.** Cada producto (`matvec`, `matmul`, la atencion) es una
sola llamada a C que lo reparte en un pool de hilos POSIX propio de cada
`NativeAccel`: el hilo que llama y los trabajadores toman bloques de unas
2^14 multiplicaciones-suma (`NATIVE_CHUNK_MACS`, `chunk_macs=`) de un contador
atomico, asi que los nucleos rapidos (de rendimiento, o libres) hacen mas
bloques que los lentos. Un producto de menos de dos bloques corre solo en el
hilo que llama. Cada fila (o par query, cabeza KV) se calcula siempre con el
mismo codigo: los resultados son identicos bit a bit con cualquier numero de
hilos. Entre productos los trabajadores esperan girando 20 us
(`NATIVE_SPIN_NS`, `spin_ns=`) y despues duermen. Por defecto `threads` son
las CPUs que puede usar el proceso (`os.sched_getaffinity`, maximo 32). Un
solo producto usa el pool a la vez: otro hilo que llame al mismo backend
calcula en su propio hilo, sin bloquearse. `close()` espera los productos en
curso y une los hilos (tambien al recolectar el backend sin cerrarlo); en un
proceso hijo tras `fork()` el backend crea su propio pool.
`describe()["pool_threads"]` dice cuantos hilos trabajan (menos que `threads`
si el sistema no deja crear mas). En un i7-1355U (12 hilos, carga media por
debajo de 1,5 al empezar cada medida, `benchmarks/graph_llm.py`), frente al
reparto anterior con `ThreadPoolExecutor`: Qwen3-0.6B Q8_0 con un prompt de
229 tokens genera a 20-23 tokens/s (antes 10-12) y procesa el prompt a 70-76
tokens/s (antes 42-44); con 571 tokens de prompt, 11-11,5 tokens/s (antes
8,5-8,8) y 52-62 de prompt (antes 37). Qwen3-4B Q4_K_M: 2,1 tokens/s (antes
1,7) y 6,4 de prompt (antes 5,5). Los logits y la cache KV dan el mismo
SHA-256 que antes, con 1, 5 o 12 hilos. `process`
deja en el proceso principal las matrices de menos de 2^18 (`PROCESS_MIN_MACS`),
donde la comunicacion costaria mas que el calculo, y escala poco (4-6x con 12
procesos) porque sigue calculando con Python.

### Memoria

La cache KV ocupa `capas x 2 x kv_heads x head_dim x 8` bytes por token
(~460 KB en Qwen3-0.6B, ~1,9 GB con 4096 tokens). Las matrices ocupan 4 bytes
por parametro con `python` y `process` (~2,4 GB para 0,6B, aunque el GGUF este
en Q8_0); con `native`, los bytes de su dtype (Q8_0 ~1,06 bytes por parametro,
F16/BF16 2, F32 4; los tensores con `encoding` json se guardan como F32 o F64).

## Leer pesos safetensors y GGUF

`wsbuilder.weights` lee los pesos publicados en los dos formatos mas comunes
sin dependencias: **safetensors** (tambien repartido en varios
archivos con `model.safetensors.index.json`) y **GGUF** versiones 2 y 3
(llama.cpp). El archivo se abre con `mmap` de solo lectura y cada tensor se lee
cuando se pide.

```python
from wsbuilder import open_weights

with open_weights("qwen3-0.6b-q8_0.gguf") as weights:   # o .safetensors / .index.json
    weights.format, weights.architecture                 # "gguf", "qwen3"
    weights.metadata["qwen3.block_count"]
    weights.summary()                                    # JSON acotado: tensores, dtypes...
    embd = weights.tensor("token_embd.weight")
    embd.shape, embd.dtype                               # orden por filas, "Q8_0"
    embd.raw()                                           # memoryview de solo lectura, sin copia
    embd.to_array()                                      # array("f") descuantizado
```

- **Lectores.** `SafetensorsReader`, `ShardedSafetensors` y `GGUFReader`
  comparten interfaz: `tensor(nombre)`, `names()`, `in`, `len()`,
  `parameter_count`, `metadata`, `summary()` y `close()` (idempotente, tambien
  como `with`). `detect_weights_format(path)` devuelve `"safetensors"`,
  `"gguf"` o `None` leyendo solo la cabecera.
- **Tensores.** `WeightTensor` expone `name`, `shape` (orden por filas: en GGUF
  se invierten las dimensiones, que el formato guarda de la mas interna a la
  mas externa), `dtype`, `element_count`, `nbytes`, `raw()`, `to_array()`,
  `values()` y `rows()`.
- **Tipos.** Se convierten `F64`, `F32`, `F16`, `BF16` y los enteros (`I8` a
  `I64`, `U8` a `U64`, `BOOL`); de los tipos cuantizados de GGUF se
  descuantizan `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0` y `Q2_K`, `Q3_K`,
  `Q4_K`, `Q5_K`, `Q6_K` y `Q8_K` (`DEQUANTIZED_TYPES`), cada valor igual bit
  a bit al float32 de `dequantize_row_*` de ggml. El resto (`IQ*`, `TQ*`,
  `MXFP4`, `F8_*`...) solo da sus bytes con `raw()`; `to_array()` lanza
  `NotImplementedError`.
- **Entrada no confiable.** Antes de devolver el lector se comprueban
  cabeceras, conteos (`max_tensors`, `max_kv`), longitudes de cadenas
  (`max_string_bytes`), formas, tamanos, alineacion, limites y solapes; un
  archivo invalido lanza `WeightsFormatError` (subclase de `ValueError`). En
  un indice se rechazan rutas absolutas y `..`.
- **Cierre.** Las vistas de `raw()` siguen siendo validas tras `close()`; el
  mapeo se libera al soltar la ultima (`view.release()` o `with`).
- **Resumen.** En `summary()` los arreglos largos (como el vocabulario de un
  GGUF) aparecen como `{"type": "array", "item_type": ..., "length": n}`.

## Guardar modelos: el almacen

```python
from wsbuilder import ModelStore

store = ModelStore()          # $WSBUILDER_MODELS o ~/.cache/wsbuilder/models
record = store.import_file("descargas/mi-modelo.ndjson")
print(record.id, record.summary["architecture"], record.summary["parameters"])

for model in store.list():
    print(model.id, model.format, model.size, model.sha256)

store.export(record.id, "/backup/")        # copia el archivo fuera del almacen
store.verify(record.id)                    # recalcula el SHA-256
store.rename(record.id, "Mi modelo")
with store.open(record.id) as reader:      # ModelReader sobre el archivo guardado
    reader.tensor("capa.0.weight").values()
store.remove(record.id)
```

- Cada modelo vive en `<raiz>/<id>/` junto a un `manifest.json` con su nombre,
  formato, tamano, SHA-256, origen y un resumen de sus metadatos. Como no hay
  un indice compartido, no hay nada comun que se pueda corromper. Las
  escrituras pasan por archivos temporales y `os.replace`.
- Se aceptan modelos NDJSON de wsbuilder y archivos de pesos safetensors y
  GGUF (formato `safetensors` o `gguf`; `store.open()` devuelve su lector;
  `store.load()` ejecuta un GGUF tal cual y lanza `NotImplementedError` con un
  safetensors). Otros archivos se rechazan salvo
  que se pase `require_known_format=False` (quedan guardados con formato
  `unknown`, pero no se pueden abrir). Con la opcion por defecto un archivo
  malformado nunca entra al almacen; con `require_known_format=False` se guarda
  como `unknown`.
- `import_file(..., move=True)` mueve el archivo en vez de copiarlo. Si
  recibe un `model.json` o un directorio, lo importa como modelo de grafo
  (`import_graph`).

El resumen incluye `name`, `architecture`, `parameters`, `tensors`, `dtypes`
(valores por tipo), `metadata` y `file_size`.

### Modelos de grafo en el almacen

Un modelo de grafo (`model.json` mas los pesos y el tokenizador que referencia)
se guarda con formato `graph`:

```python
from wsbuilder import ModelStore

store = ModelStore()
record = store.convert("qwen3-0.6b-q8_0.gguf")  # un archivo .gguf, guardado como grafo
gguf = store.import_file("qwen3-0.6b-q8_0.gguf") # o el GGUF tal cual (tambien se ejecuta)
graph = store.convert(gguf.id, dtype="F16")      # un GGUF ya guardado, por su id
local = store.import_graph("qwen3-graph/")       # un model.json o su directorio

bot = store.load(record.id, accel="auto", max_context=2048, temperature=0.7)
print(bot.chat("Hola"))
store.export(record.id, "/backup/qwen3")         # copia el directorio completo
store.verify(record.id)                          # comprueba todos los archivos
```

- **Contenido.** El directorio del modelo tiene `model.json`, los archivos que
  referencia (con su nombre relativo) y `manifest.json`. `record.filename` es
  `model.json`, `record.size` la suma de todos los archivos y `record.sha256`
  el del `model.json`. El resumen tiene `architecture`, `name`, `config`,
  `generation`, `chat_template`, `parameters`, `tensors`, `dtypes`, `weights`,
  `tokenizer` y `files` (`{nombre: {"size", "sha256"}}` de cada archivo).
- **`import_graph(path, name=None, model_id=None, move=False)`.** Copia (o
  mueve) solo `model.json` y los archivos que referencia; rechaza referencias
  absolutas, con `..`, a nombres reservados (`model.json`, `manifest.json`),
  repetidas o que salen del directorio por un enlace simbolico. Valida la copia
  sin ejecutar el modelo: el `model.json`, cada registro de los pesos, que
  existan los tensores del grafo y que el tokenizador cargue. El directorio
  aparece en el almacen con un unico `os.replace` (manifiesto incluido); un
  fallo no deja nada en el almacen ni en `.staging`, y con `move=True`
  devuelve los archivos a su sitio.
- **`convert(source, name=None, model_id=None, dtype=None)`.** `source` es el
  id de un GGUF guardado o la ruta de un archivo `.gguf`; un texto que
  coincide con un id se toma como id. Otro formato lanza `ValueError`; una
  arquitectura no soportada, el `NotImplementedError` del conversor. El
  origen queda como `convert:<id o ruta>`.
- **`load(id, accel=None, max_context=None, **opciones)`.** Usa
  `LanguageModel.from_graph`; `accel`, `max_context` y `fast` van a `GraphModel` y el
  resto son opciones de generacion por defecto.
- **`open(id)`** devuelve el `ModelReader` de los pesos (no ejecuta el modelo).

## Descargar modelos

Un fichero de modelo (`.gguf`, `.ndjson`) desde una URL HTTPS:

```python
from wsbuilder import ModelStore

store = ModelStore()
record = store.download("https://example.com/qwen3-0.6b-q8_0.gguf", sha256="...",
                        progress=lambda done, total: print(done, total))
```

- **Verificacion.** Con `sha256=` el resultado se comprueba; si no coincide,
  el archivo se borra y se lanza `DownloadError`.
- **Reanudacion.** Si la descarga se corta, el siguiente intento continua desde
  el archivo `.part` con una peticion `Range`. Solo se reanuda cuando hay un
  SHA-256 con el que verificar el resultado.
- **Limites.** Solo se aceptan URLs `https://`. `max_bytes` acota el tamano
  (200 GiB por defecto) y `cancel_event` permite cancelar la descarga.
- **Token.** `token=` se envia como `Authorization: Bearer` solo al host
  original: si el servidor redirige a otro host (un CDN), la cabecera no
  viaja.

## Ejecutar modelos

Los modelos nativos guardados en el almacen se ejecutan sin configurar nada:

```python
from wsbuilder import ModelStore

store = ModelStore()
record = store.add(modelo, name="Mi bot")      # guarda un ByteLanguageModel en el almacen
bot = store.load(record.id, temperature=0.7)   # LanguageModel nativo, cacheado por id
print(bot.chat("Hola"))
for piece in bot.stream_chat([{"role": "user", "content": "precio"}], max_tokens=64):
    print(piece, end="", flush=True)
```

Las opciones de `store.load` son las opciones de generacion por defecto de ese
modelo. Un modelo guardado que no es de lenguaje (por ejemplo una red
`wsbuilder.dense`) no se puede usar para conversar: `store.load` lanza
`NotImplementedError` y la API HTTP responde 501. Tambien puedes crear un
`LanguageModel` directamente con `LanguageModel.native(modelo)` o
`LanguageModel.from_file("bot.ndjson")` (o `from_file("modelo.gguf",
format="gguf")`).

Opcionalmente, un modelo que ya sirve otro programa con la API de OpenAI se usa
con `LanguageModel.from_openai("http://localhost:11434/v1", "nombre")`.
`ModelStore(loader=...)` permite sustituir el motor nativo por uno propio:
`loader(record, **opciones)` recibe el `ModelRecord` y devuelve un
`LanguageModel`.

| Metodo | Devuelve |
| --- | --- |
| `generate(prompt, **opciones)` | El texto completado. |
| `chat(messages, **opciones)` | La respuesta del asistente. `messages` puede ser un texto o una lista de `{"role", "content"}`. |
| `chat_completion(messages, **opciones)` | `{"text", "finish_reason", "usage"}`. |
| `stream_generate`, `stream_chat` | Generadores que van entregando el texto. |

Las opciones admitidas son `max_tokens`, `temperature`, `top_p`, `top_k`,
`stop`, `seed`, `repeat_penalty`, `presence_penalty` y `frequency_penalty`.

## Servir modelos por HTTP

```python
from wsbuilder import App, ModelStore

app = App()
app.enable_security(...)  # protege estas rutas antes de exponerlas
app.enable_llm(
    ModelStore(),
    backend_options={"temperature": 0.7},   # opciones por defecto de los modelos nativos
    allow_train=True,
)
app.run("0.0.0.0", 8765)
```

| Ruta | Uso |
| --- | --- |
| `GET /api/llm/models` | Lista los modelos del almacen y los remotos. |
| `GET /api/llm/model?id=` | Devuelve el manifiesto de un modelo. |
| `POST /api/llm/chat` | Recibe `{"model", "messages", "stream"}`. Con `stream`, responde en NDJSON (`{"content": ...}` por linea). |
| `POST /api/llm/generate` | Recibe `{"model", "prompt", "stream"}`. |
| `GET /v1/models`, `POST /v1/chat/completions` | API de OpenAI, con streaming SSE incluido. Cualquier cliente de OpenAI puede apuntar a la app. |

Las rutas que modifican el disco del servidor estan desactivadas por defecto:

- `allow_download=True` activa `POST /api/llm/download` (`{"url", "sha256",
  "name"}`, solo `https://`). La descarga corre como tarea en segundo plano y
  su progreso se consulta en `GET /api/llm/tasks?id=`. `download_hosts`
  restringe los hosts permitidos.
- `allow_import=True` activa `POST /api/llm/import` (`{"path", "format"}`;
  `format` opcional: `gguf`, `graph` o `ndjson`; tambien un `model.json` o su
  directorio) y `POST /api/llm/convert`
  (`{"source", "name", "dtype"}`: un GGUF, por su id del almacen o una ruta
  del servidor, guardado como grafo), que corre como tarea consultable en `GET /api/llm/tasks?id=`.
- `allow_delete=True` activa `POST /api/llm/delete` (`{"id"}`).
- `allow_train=True` activa `POST /api/llm/train`: entrena un modelo nativo en
  segundo plano y lo guarda en el almacen. Recibe `{"name", "texts"}` o
  `{"name", "conversations"}` y, opcionalmente, `context`, `embedding`,
  `hidden`, `epochs`, `learning_rate` y `seed`. Responde `{"task"}`; en
  `GET /api/llm/tasks?id=` se ven `epoch` y `loss` y, al terminar, el
  manifiesto del modelo nuevo. `train_limits` ajusta los limites de
  `DEFAULT_TRAIN_LIMITS` (1 MiB de texto, `context` 128, `embedding` 64,
  capas de hasta 512 unidades, 500 epocas).

## Tokenizador BPE (Qwen3, GPT-2, Llama 3)

`wsbuilder.bpe` incluye `BPETokenizer`, un tokenizador BPE a nivel de bytes
compatible con los de GPT-2, Qwen2/Qwen3 y Llama 3, escrito solo con la
biblioteca estandar. Lee un `tokenizer.json` (el formato estandar de tokenizadores BPE) o los metadatos
`tokenizer.ggml.*` de un GGUF (ya leidos como `dict`):

```python
from wsbuilder import BPETokenizer, format_qwen3_chat

tok = BPETokenizer.from_pretrained_dir("Qwen3-0.6B")    # tokenizer.json + tokenizer_config.json
# tok = BPETokenizer.from_file("tokenizer.json")
# tok = BPETokenizer.from_gguf_metadata(metadata)         # tokenizer.ggml.model == "gpt2"

messages = [{"role": "user", "content": "Hola"}]
ids = tok.encode_chat(messages, enable_thinking=False)   # seguro con texto no confiable
prompt = format_qwen3_chat(messages, enable_thinking=False)   # el mismo prompt como texto
text = tok.decode(ids, skip_special_tokens=True)

stream = tok.stream_decoder()             # para streaming: retiene UTF-8 incompleto
pieces = [stream.push(token_id) for token_id in ids]
```

- `encode(text, add_special_tokens=False, allow_special=True,
  split_added_tokens=True)` separa primero
  los tokens anadidos por coincidencia mas larga; con `allow_special=False` los
  especiales se tokenizan como texto normal. El valor por defecto
  (`allow_special=True`, como en Hugging Face) convierte un `<|im_end|>` escrito
  en el texto en un token de control: con entrada no confiable usa
  `encode_chat`, `allow_special=False` o `split_added_tokens=False` (este
  ultimo tampoco reconoce los tokens anadidos no especiales). `decode(ids,
  skip_special_tokens=False)` sustituye el UTF-8 invalido por U+FFFD.
- Normalizadores soportados: ninguno, `NFC`, `NFD`, `NFKC`, `NFKD` y `Sequence`
  de ellos. Pretokenizadores reconocidos: los patrones de Qwen2/Qwen3, Llama 3,
  GPT-2 y Tekken (Mistral Nemo/Small 3), implementados sin el modulo `regex`; con otro patron se lanza
  `ValueError`, salvo que se pase `pretokenizer=` (un nombre o una funcion).
- `to_json()` devuelve el `tokenizer.json` equivalente (ida y vuelta con
  `from_json`); los ids sin uso de un GGUF se guardan en la clave de extension
  `wsbuilder`.
- `from_gguf_metadata` no normaliza, como llama.cpp; pasa `normalizer="NFC"`
  para reproducir el tokenizador de Hugging Face de Qwen. Los tokens de tipo 5
  (sin uso, como `[PAD...]`) no se generan y se decodifican como texto vacio.
- `format_qwen3_chat(messages, add_generation_prompt=True,
  enable_thinking=True, system=None)` y `tok.encode_chat(...)` (mismos
  argumentos) generan el prompt ChatML de Qwen3 sin Jinja y quitan el bloque `<think>` de las respuestas anteriores a la ultima
  pregunta. `encode_chat` devuelve ids: `<|im_start|>`/`<|im_end|>` salen
  solo de la plantilla y el texto de los mensajes se codifica con
  `split_added_tokens=False`: ningun token anadido escrito en un mensaje
  (`<|im_end|>`, `<think>`, `<tool_call>`...) se convierte en su id, de modo
  que un usuario no puede inyectar un turno de sistema o de asistente. Exige
  `<|im_start|>`/`<|im_end|>` como tokens especiales. `system=` anade un
  primer mensaje de sistema (`ValueError` si los mensajes ya empiezan por uno). Los roles `tool` y las llamadas a
  herramientas aun no estan soportados.

## Tokenizador SentencePiece (GGUF)

Los GGUF de Gemma, Phi-3, Llama 2 y Mistral traen un vocabulario
SentencePiece (`tokenizer.ggml.model == "llama"`): una cadena, una puntuacion y
un tipo por token. `SentencePieceTokenizer` codifica como `llm_tokenizer_spm`
de llama.cpp, sin la libreria `sentencepiece`:

```python
from wsbuilder import GGUFReader, SentencePieceTokenizer

with GGUFReader("gemma-2b.gguf") as reader:
    tok = SentencePieceTokenizer.from_gguf_metadata(reader.metadata)
ids = tok.encode("Hola mundo", add_special_tokens=True)   # BOS si add_bos_token
tok.decode(ids)
copy = SentencePieceTokenizer.from_json(tok.to_json())    # el tokenizer.json del grafo
```

- Separa primero los tokens especiales (tipos control, definido por el
  usuario y desconocido; con `allow_special=False` solo los definidos por el
  usuario, como llama.cpp sin `parse_special`, y con
  `split_added_tokens=False` ninguno). Cada trozo de texto recibe un espacio
  inicial si `add_space_prefix` (por defecto, salvo que el GGUF diga lo
  contrario, como Gemma), los espacios pasan a `▁` y se unen los pares de
  simbolos vecinos cuya union es un token, siempre el de mayor puntuacion
  primero (a igualdad, el de la izquierda). Un simbolo que no es token se
  emite como sus bytes UTF-8 (`<0xXX>`).
- `decode` devuelve `▁` como espacio y los tokens de byte como sus bytes; no
  quita el espacio inicial (la salida en streaming de llama.cpp tampoco). Los
  tokens sin uso (tipo 5) no producen texto.
- `to_json()` escribe un documento propio (`"format":
  "wsbuilder-sentencepiece"`) con tokens, puntuaciones, tipos e ids especiales.

## Redes propias

Las redes de `NeuralNetwork` se guardan en el mismo formato NDJSON, con la
arquitectura `wsbuilder.dense`:

```python
network.save("xor.ndjson", name="xor")          # dtype="F64" (exacto), "F32" o "F16"
same = NeuralNetwork.load("xor.ndjson")          # mismas predicciones

record = store.import_file("xor.ndjson")
same = store.load_network(record.id)
```
