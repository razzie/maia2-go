# Maia2 in pure Go

Run the released Maia2 Rapid and Blitz chess models on a CPU using a static Go
binary. No Python, PyTorch installation, ONNX Runtime, CGO, or C/C++ libraries
are needed for building, downloading weights, or inference. Original `.pt`
checkpoints are read directly as data; there is no export or conversion step.

The model takes a FEN and both players' ratings, and returns a probability for
every legal move plus an expected game score. This is position inference, not a
tree search engine. A UCI command exposes policy sampling to chess GUIs.

## Docker

```sh
docker compose up --build -d
docker compose logs -f maia2
```

The download service fetches the official Rapid checkpoint (about 280 MB),
checks its published SHA-256, and saves it in a persistent Docker volume. The
API starts after that succeeds, at `http://127.0.0.1:8080`. Later starts verify
and reuse the cached file. Inference needs no network access. The final image
is about 11 MB without weights, contains the static binary and CA certificates,
and serves as UID 65532 with the model volume mounted read-only.

```sh
curl -s http://localhost:8080/healthz

curl -s http://localhost:8080/predict \
  -H 'Content-Type: application/json' \
  --data '{
    "fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "elo_self": 1500,
    "elo_opponent": 1500
  }'
```

The response contains `moves`, sorted by descending `probability`, with UCI move
strings such as `g1f3`. Probabilities sum to 1 over all legal moves. Ratings
default to 1500 when omitted; `fen` is required. Invalid FENs, terminal positions,
negative ratings, malformed JSON, and unknown fields return HTTP 400. A second
simultaneous prediction returns HTTP 503 with `Retry-After: 1`; this keeps CPU
and temporary memory use bounded.

`white_expected_score` is always from White's perspective.
`side_to_move_expected_score` is from the active player's perspective. Both
use win = 1, draw = 0.5, loss = 0; they are not calibrated win probabilities.

To stop the service while keeping its model cache:

```sh
docker compose down
```

To run a checkpoint already on disk, including Blitz:

```sh
docker build -t maia2-go .
mkdir -p models
docker run --rm --user "$(id -u):$(id -g)" \
  -v "$PWD/models:/models" maia2-go download -type blitz -dir /models

docker run --rm --network none \
  -v "$PWD/models:/models:ro" maia2-go \
  infer -model /models/blitz_model.pt -elo-self 1500 -elo-opponent 1800

docker run --rm -p 127.0.0.1:8080:8080 \
  -v "$PWD/models:/models:ro" maia2-go \
  serve -model /models/blitz_model.pt
```

## Local Go

Go 1.24 or newer:

```sh
CGO_ENABLED=0 go build -buildvcs=false -o maia2 ./cmd/maia2
./maia2 download -type rapid
./maia2 infer -elo-self 1500 -elo-opponent 1800
./maia2 infer -fen 'rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1'
./maia2 serve -addr 127.0.0.1:8080
./maia2 uci -model models/rapid_model.pt
```

Use `-model models/blitz_model.pt` with `infer`, `serve`, or `uci` to select Blitz.
`download -dir PATH` changes the download destination. Downloads are atomic;
an invalid existing cache is reported without replacing it. Google Drive quota
or confirmation pages fail the checksum check rather than being saved as models.

## UCI chess GUIs

Build and download a checkpoint using the commands above, then configure your
chess GUI to launch the `maia2` binary with arguments
`uci -model /absolute/path/to/models/rapid_model.pt`. The model path is local; this
command does not download checkpoints. Protocol output goes to stdout and
startup logs go to stderr.

The engine advertises `EloSelf` and `EloOpponent` options (integers from 0 to
5000, both defaulting to 1500). They use Maia2's existing Elo categories: below
1100, 100-point buckets through 1999, and 2000 or above. `EloSelf` always refers
to Maia's side, regardless of color. For example, a GUI sends:

```text
uci
setoption name EloSelf value 600
setoption name EloOpponent value 800
isready
position startpos moves e2e4
go wtime 60000 btime 60000
```

Each `go` samples one legal move from the native policy and emits `bestmove`.
`position startpos` and six-field `position fen` support optional UCI move lists;
moves are applied in order and only the final position is passed to Maia2.
`ucinewgame` resets the position to the starting board. Checkmate and stalemate
return `bestmove 0000`.

This is policy inference without tree search: clock, depth, node, and mate limits
do not change the evaluation, and no centipawn scores are reported. `searchmoves`
restricts sampling. `go infinite` holds its result until `stop`; `go ponder`
holds it until `ponderhit` or `stop`. `isready` and `quit` remain responsive during
inference. `stop` releases a finished result immediately, or waits for the current
forward pass, which cannot be interrupted. Rating inputs describe human move
conditioning, not measured engine strength.

## Library

The root package is `maia2`. It exposes `Load`, `Model.Predict`,
`Prediction.Sample`, `Prediction.SampleWithOptions`, and `Download`; using it
requires neither Docker nor a running HTTP server. Load a checkpoint once and
reuse it across games and rating
levels. There is no model download during `Load` or `Predict`.

For another local Go project, add this module with a local replacement (adjust
the path to your checkout):

```sh
go mod edit -require=maia2-go@v0.0.0 \
  -replace=maia2-go=/absolute/path/to/maia2-go
```

Then import it in your application and run `go mod tidy`. The module is currently
named `maia2-go`; a remote `go get` installation needs a published repository and
the corresponding module path.

```go
package main

import (
    "fmt"
    "log"

    maia2 "maia2-go"
)

func main() {
    model, err := maia2.Load("/path/to/maia2-go/models/rapid_model.pt")
    if err != nil {
        log.Fatal(err)
    }
    // On the bot's turn: bot rating first, human rating second.
    prediction, err := model.Predict(maia2.StartFEN, 1000, 1500)
    if err != nil {
        log.Fatal(err)
    }
    move, err := prediction.Sample()
    if err != nil {
        log.Fatal(err)
    }
    fmt.Println(move.UCI) // Apply this legal move with your chess/game library.
}
```

`prediction.Moves` also exposes the complete probability distribution. `Sample`
selects from that distribution, giving varied play. `prediction.Moves[0]` always
chooses the most likely move. Sampling leaves the prediction unchanged and
does not add extra weakening. A fresh prediction is needed after each move.

To download or verify a model from library code, call
`maia2.Download(ctx, "rapid", "models")` with a `context.Context`, then pass the
returned filename to `maia2.Load`. This is optional if you already have weights.

Load once and reuse the model. `Predict` is safe for concurrent calls, with
independent intermediate buffers for each call. Checkpoint loading only supports
the released architecture with float32 weights in PyTorch's ZIP format. Use
trusted local checkpoints; the API does not accept uploaded models. GPU execution,
training, and quantized checkpoints are outside this project's scope.

## Playing at different skill levels

**One checkpoint covers all supported ratings.** Rapid and Blitz are alternative
models trained for different time controls, not difficulty levels. Download
Rapid to start; you only need Blitz if you want its different time-control model.
Changing a rating is just changing the arguments to `Predict`; neither a reload
nor another download is required. The HTTP API's `elo_self` and `elo_opponent`
fields use the same categories.

The two rating inputs are categorized independently using the
[upstream Elo mapping](https://github.com/CSSLab/maia2/blob/73dcf5009c71018731e9d35bf417a1a9a496efc8/maia2/utils.py):

| Rating input | Model category |
| --- | --- |
| 0–1099 | One shared lowest category |
| 1100–1999 | Nine 100-point categories: 1100–1199, 1200–1299, …, 1900–1999 |
| 2000 and above | One shared highest category |

For the easiest native setting, use a bot rating of **1000** and sample moves.
The second rating is your approximate rating, because predictions are also
conditioned on the opponent. On the bot's turn the bot's rating goes first,
whether it plays White or Black.

**There are no distinct 400, 600, 800, or 1000 levels in this model.** With the
same position and opponent input, these all produce identical probabilities.
The lowest category represents a broad group of players, not a calibrated
absolute beginner. Setting a smaller number cannot make it weaker within that
category, and no playing-strength rating is guaranteed. Further weakening for
brand-new players would need an additional move-selection policy and measured
calibration. The sampling controls below let you experiment without labeling
settings with an unmeasured Elo.

A small terminal game demonstrates the public library API:

```sh
go run -buildvcs=false ./examples/play -bot-elo 1000 -human-elo 800
```

You play White. Enter UCI moves such as `e2e4`, `g1f3`, or `e7e8q` for a promotion;
enter `quit` to exit. To try a higher category, change `-bot-elo` to `1200`, `1500`,
or `1900`, using the same checkpoint. The example uses the existing chess library
to maintain game state and the Maia2 library to sample Black's replies.

### Temperature, top-k, and nucleus sampling

The library can flatten the policy and restrict the candidate set without
downloading another model:

```go
move, err := prediction.SampleWithOptions(maia2.SamplingOptions{
    Temperature: 2.0,
    TopK:        5,
    TopP:        0.85,
})
```

Or try the same controls in the terminal game:

```sh
go run -buildvcs=false ./examples/play -bot-elo 1000 -human-elo 800 \
  -temperature 2.0 -top-k 5 -top-p 0.85
```

`Temperature > 1` flattens relative probabilities; values between 0 and 1 sharpen
them. Adjusted weights are proportional to `p^(1/Temperature)`. `TopK` keeps at
most K moves ranked by the model's original probability. `TopP` then keeps the
smallest sorted prefix reaching at least that fraction of the remaining,
temperature-adjusted mass, including the move that crosses the threshold. The
retained weights are renormalized for sampling. If both filters are set, both
apply. For nucleus-only sampling, leave `TopK` at zero.

The zero-valued options struct preserves native sampling: temperature 0 means
the default 1, top-k 0 disables its filter, and top-p 0 or 1 disables its filter.
Negative or non-finite settings and top-p above 1 are rejected. Zero-probability
moves remain excluded. Neither sampling method mutates the prediction, and a
returned move's `Probability` remains the original model probability.

These are **experimental move-selection controls, not calibrated 600–800 Elo
presets**. Maia's policy ranks how likely people are to play moves; it does not
rank engine strength. The top five can include a blunder or an unusual move.
Removing low-probability moves can also remove beginner mistakes, so filtering
does not guarantee weaker play. Actual playing strength needs games against
opponents with known ratings at a specified time control and rating scale.

### Maia-3

[Maia-3](https://github.com/CSSLab/maia3) offers a 5M-parameter checkpoint and
[continuous Elo conditioning](https://github.com/CSSLab/maia3/blob/1e13597c42d4858b7cfd7cfdae01e297263364b2/maia3/models.py#L337),
so inputs such as 600 and 800 are not collapsed into Maia-2's lowest bucket.
Its released model uses a different architecture and input encoding; this
library cannot load it as a replacement Maia-2 checkpoint. Supporting it while
keeping inference pure Go would require another native forward pass and parity
tests. An Elo input alone would still not certify the bot's measured strength.

## Verification

```sh
CGO_ENABLED=0 go test ./...
go test -race ./...
go vet ./...

# Optional real-model parity tests; no Python is executed.
./maia2 download -type rapid
./maia2 download -type blitz
MAIA2_TEST_RAPID_PATH="$PWD/models/rapid_model.pt" \
MAIA2_TEST_BLITZ_PATH="$PWD/models/blitz_model.pt" \
  CGO_ENABLED=0 go test ./... -v -count=1
```

The regular suite checks numerical operations, all 64 reference encodings and
legal move masks, Elo categories, invalid inputs, checkpoint decoding, download
integrity, the HTTP API, and UCI sessions. The real-model tests skip when their
environment variables are absent; Docker's build runs the regular suite without downloading
weights.

Verified on linux/amd64 against 360 Rapid and 360 Blitz reference predictions:

| Model | Top move matches | Maximum probability error | Maximum expected score error |
| --- | ---: | ---: | ---: |
| Rapid | 360/360 | 1.13e-6 | 1.06e-6 |
| Blitz | 360/360 | 1.85e-6 | 5.07e-7 |

The reference cases include openings, middlegames, endgames, both colors,
promotions, and six rating pairs. Linux arm64 cross-compilation is also checked;
runtime parity on arm64 has not been measured. Docker inference was checked with
networking disabled, and the live container's health and prediction endpoints
were exercised.

## Implementation and sources

The Go forward pass follows [CSSLab's Maia2 implementation](https://github.com/CSSLab/maia2/tree/73dcf5009c71018731e9d35bf417a1a9a496efc8):
five residual CNN blocks, eight 1024-dimensional tokens, two 16-head
Elo-conditioned transformer blocks, and policy/value heads. Dropout is inactive
for inference; optimizer tensors and the auxiliary training head are not loaded.
Gonum supplies pure Go BLAS, GoPickle decodes the checkpoint metadata, and
notnil/chess generates legal moves. Storage sizes, model tensor shapes, and finite
weights are checked when loading.

Black-to-move boards are flipped vertically and colors exchanged. The 18 input
planes, 1880-move vocabulary order, promotion handling, and legal-move softmax
match upstream. Elo categories are `<1100`, 100-point buckets from 1100 through
1999, and `>=2000`; ratings within a bucket produce the same conditioning.

Model URLs and hashes come from [upstream model.py](https://github.com/CSSLab/maia2/blob/73dcf5009c71018731e9d35bf417a1a9a496efc8/maia2/model.py).
The committed reference fixtures were generated by the authors of
[IndieFoundry/maia2-onnx](https://github.com/IndieFoundry/maia2-onnx/tree/abe12b13a546d5cdad2ace53343adcf721537b08)
using the upstream PyTorch implementation. This project consumes their JSON
fixtures and never invokes their Python or ONNX code. Fixture attribution is in
[testdata/LICENSE](testdata/LICENSE); dependency and upstream notices are in
[THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES).
