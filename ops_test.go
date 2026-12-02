package maia2

import (
	"math"
	"math/rand/v2"
	"testing"

	"maia2-go/internal/weights"
)

func TestLinear(t *testing.T) {
	l := linear{in: 2, out: 3, w: []float32{1, 2, 3, 4, 5, 6}, b: []float32{1, 2, 3}}
	got := l.apply([]float32{2, 3, 4, 5})
	want := []float32{9, 20, 31, 15, 34, 53}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("linear: got %v, want %v", got, want)
		}
	}
}

func TestConvAgainstDirect(t *testing.T) {
	rng := rand.New(rand.NewPCG(123, 456))
	c := conv{in: 2, out: 3, w: make([]float32, 3*2*9), scale: []float32{0.5, 2, -1}, bias: []float32{1, -2, 3}}
	x := make([]float32, 2*64)
	for i := range x {
		x[i] = rng.Float32() - 0.5
	}
	for i := range c.w {
		c.w[i] = rng.Float32() - 0.5
	}
	got := c.apply(x)
	for out := range c.out {
		for y := range 8 {
			for xx := range 8 {
				var sum float64
				for in := range c.in {
					for dy := range 3 {
						for dx := range 3 {
							iy, ix := y+dy-1, xx+dx-1
							if iy >= 0 && iy < 8 && ix >= 0 && ix < 8 {
								sum += float64(x[in*64+iy*8+ix]) * float64(c.w[(out*c.in+in)*9+dy*3+dx])
							}
						}
					}
				}
				want := sum*float64(c.scale[out]) + float64(c.bias[out])
				if math.Abs(float64(got[out*64+y*8+xx])-want) > 1e-6 {
					t.Fatalf("convolution differs at %d/%d/%d", out, y, xx)
				}
			}
		}
	}
}

func TestNormalizations(t *testing.T) {
	x := (layerNorm{w: []float32{1, 1, 1}, b: []float32{0, 0, 0}}).apply([]float32{1, 2, 3, 7, 7, 7})
	if math.Abs(float64(x[0])+1.2247357) > 1e-6 || x[1] != 0 || x[3] != 0 || x[4] != 0 || x[5] != 0 {
		t.Fatalf("layer norm: %v", x)
	}
	scores := []float32{1000, 1001, 1002}
	softmax(scores)
	if math.Abs(float64(scores[2])-0.66524096) > 1e-6 {
		t.Fatalf("softmax: %v", scores)
	}
	v := []float32{-1, 0, 1}
	gelu(v)
	if math.Abs(float64(v[0])+0.15865525) > 1e-6 || v[1] != 0 || math.Abs(float64(v[2])-0.84134475) > 1e-6 {
		t.Fatalf("GELU: %v", v)
	}
}

func TestMissingWeights(t *testing.T) {
	if _, err := newModel(map[string]weights.Tensor{}); err == nil {
		t.Fatal("accepted missing weights")
	}
}
