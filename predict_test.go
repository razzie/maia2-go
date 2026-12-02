package maia2

import (
	"encoding/json"
	"math"
	"os"
	"slices"
	"sort"
	"strings"
	"sync"
	"testing"
)

func TestReferenceEncoding(t *testing.T) {
	var fixture struct {
		Positions []struct {
			FEN         string
			Ones, Legal []int
		}
		EloCategories [][]float64
	}
	readJSON(t, "testdata/encoding.json", &fixture)
	if len(fixture.Positions) != 64 {
		t.Fatalf("expected 64 reference positions, got %d", len(fixture.Positions))
	}
	for _, position := range fixture.Positions {
		x, moves, black, err := encode(position.FEN)
		if err != nil {
			t.Fatalf("%s: %v", position.FEN, err)
		}
		var ones []int
		for i, v := range x {
			if v == 1 {
				ones = append(ones, i)
			} else if v != 0 {
				t.Fatalf("unexpected input value %v", v)
			}
		}
		if !slices.Equal(ones, position.Ones) {
			t.Errorf("tensor encoding differs for %s", position.FEN)
		}
		var legal []int
		for _, move := range moves {
			if black {
				move = mirrorMove(move)
			}
			index, ok := moveIndices[move]
			if !ok {
				t.Fatalf("missing move %s", move)
			}
			legal = append(legal, index)
		}
		sort.Ints(legal)
		sort.Ints(position.Legal)
		if !slices.Equal(legal, position.Legal) {
			t.Errorf("legal move indices differ for %s: got %v, want %v", position.FEN, legal, position.Legal)
		}
	}
	for _, probe := range fixture.EloCategories {
		if got := eloCategory(int(probe[0])); got != int(probe[1]) {
			t.Errorf("eloCategory(%g)=%d, want %g", probe[0], got, probe[1])
		}
	}
}

func TestVocabulary(t *testing.T) {
	if len(vocabulary()) != 1880 || len(moveIndices) != 1880 {
		t.Fatal("vocabulary must contain 1880 unique moves")
	}
	for _, move := range []string{"a1h8", "e1g1", "e1c1", "a7a8q", "h7g8n"} {
		if _, ok := moveIndices[move]; !ok {
			t.Errorf("missing %s", move)
		}
		if mirrorMove(mirrorMove(move)) != move {
			t.Errorf("mirror is not reversible: %s", move)
		}
	}
}

func TestInvalidPositions(t *testing.T) {
	for _, fen := range []string{
		"", "broken", strings.Repeat("x", 257),
		"8/8/8/8/8/8/8/8 w - - 0 1",
		"7k/6Q1/6K1/8/8/8/8/8 b - - 0 1",
		"7k/5Q2/6K1/8/8/8/8/8 b - - 0 1",
	} {
		if _, _, _, err := encode(fen); err == nil {
			t.Errorf("accepted %q", fen)
		}
	}
	if _, err := new(Model).Predict(StartFEN, -1, 1500); err == nil {
		t.Error("negative Elo accepted")
	}
}

// Set either or both paths to enable numerical parity against the published
// PyTorch-generated fixtures. The tests themselves never run Python.
func TestModelParity(t *testing.T) {
	for _, kind := range []string{"rapid", "blitz"} {
		t.Run(kind, func(t *testing.T) {
			filename := os.Getenv("MAIA2_TEST_" + strings.ToUpper(kind) + "_PATH")
			if filename == "" {
				t.Skip("set MAIA2_TEST_" + strings.ToUpper(kind) + "_PATH to a released checkpoint")
			}
			model, err := Load(filename)
			if err != nil {
				t.Fatal(err)
			}
			var fixtures []struct {
				FEN              string
				EloSelf, EloOppo int
				Top10            []struct {
					UCI string
					P   float64
				}
				NumLegal   int
				ValueLogit float64
			}
			readJSON(t, "testdata/golden-"+kind+".json", &fixtures)
			var maxProbabilityError, maxValueError float64
			for i, fixture := range fixtures {
				prediction, err := model.Predict(fixture.FEN, fixture.EloSelf, fixture.EloOppo)
				if err != nil {
					t.Fatalf("case %d: %v", i, err)
				}
				if len(prediction.Moves) != fixture.NumLegal {
					t.Fatalf("case %d: wrong legal move count", i)
				}
				probabilities := make(map[string]float32)
				var sum float64
				for _, move := range prediction.Moves {
					probabilities[move.UCI] = move.Probability
					sum += float64(move.Probability)
				}
				if math.Abs(sum-1) > 2e-6 {
					t.Errorf("case %d: probabilities sum to %g", i, sum)
				}
				if prediction.Moves[0].UCI != fixture.Top10[0].UCI {
					t.Errorf("case %d: top move %s, expected %s", i, prediction.Moves[0].UCI, fixture.Top10[0].UCI)
				}
				for _, want := range fixture.Top10 {
					delta := math.Abs(float64(probabilities[want.UCI]) - want.P)
					maxProbabilityError = max(maxProbabilityError, delta)
					if delta > 2e-5 {
						t.Errorf("case %d, %s: probability error %g", i, want.UCI, delta)
					}
				}
				stm := min(max(fixture.ValueLogit/2+0.5, 0), 1)
				white := stm
				if strings.Fields(fixture.FEN)[1] == "b" {
					white = 1 - stm
				}
				valueError := max(math.Abs(float64(prediction.WhiteExpectedScore)-white), math.Abs(float64(prediction.SideToMoveExpectedScore)-stm))
				maxValueError = max(maxValueError, valueError)
				if valueError > 2e-5 {
					t.Errorf("case %d: expected score error %g", i, valueError)
				}
			}
			t.Logf("%d positions: max probability error %.3g, max expected score error %.3g", len(fixtures), maxProbabilityError, maxValueError)
		})
	}
}

func readJSON(t *testing.T, filename string, value any) {
	t.Helper()
	data, err := os.ReadFile(filename)
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(data, value); err != nil {
		t.Fatal(err)
	}
}

func TestPredictConcurrent(t *testing.T) {
	filename := os.Getenv("MAIA2_TEST_RAPID_PATH")
	if filename == "" {
		t.Skip("set MAIA2_TEST_RAPID_PATH to a released checkpoint")
	}
	model, err := Load(filename)
	if err != nil {
		t.Fatal(err)
	}
	want, err := model.Predict(StartFEN, 1500, 1800)
	if err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	for range 4 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			got, err := model.Predict(StartFEN, 1500, 1800)
			if err != nil {
				t.Error(err)
				return
			}
			if !slices.Equal(got.Moves, want.Moves) || got.WhiteExpectedScore != want.WhiteExpectedScore {
				t.Error("concurrent predictions differ")
			}
		}()
	}
	wg.Wait()
}
