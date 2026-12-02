package maia2

import (
	"math"

	"gonum.org/v1/gonum/blas"
	"gonum.org/v1/gonum/blas/blas32"
)

type linear struct {
	in, out int
	w, b    []float32
}

func (l linear) apply(x []float32) []float32 {
	n := len(x) / l.in
	y := make([]float32, n*l.out)
	blas32.Gemm(blas.NoTrans, blas.Trans, 1,
		blas32.General{Rows: n, Cols: l.in, Stride: l.in, Data: x},
		blas32.General{Rows: l.out, Cols: l.in, Stride: l.in, Data: l.w},
		0, blas32.General{Rows: n, Cols: l.out, Stride: l.out, Data: y})
	if l.b != nil {
		for i := range n {
			add(y[i*l.out:(i+1)*l.out], l.b)
		}
	}
	return y
}

type layerNorm struct{ w, b []float32 }

func (l layerNorm) apply(x []float32) []float32 {
	y := make([]float32, len(x))
	d := len(l.w)
	for offset := 0; offset < len(x); offset += d {
		var mean, variance float64
		for _, v := range x[offset : offset+d] {
			mean += float64(v)
		}
		mean /= float64(d)
		for _, v := range x[offset : offset+d] {
			delta := float64(v) - mean
			variance += delta * delta
		}
		scale := 1 / math.Sqrt(variance/float64(d)+1e-5)
		for i := range d {
			y[offset+i] = float32((float64(x[offset+i])-mean)*scale)*l.w[i] + l.b[i]
		}
	}
	return y
}

type conv struct {
	in, out        int
	w, scale, bias []float32
}

// im2col turns the padded 3x3 convolution into a matrix multiply.
func (c conv) apply(x []float32) []float32 {
	k := c.in * 9
	columns := make([]float32, k*64)
	for channel := range c.in {
		for dy := range 3 {
			for dx := range 3 {
				row := columns[(channel*9+dy*3+dx)*64:]
				for y := range 8 {
					for xx := range 8 {
						iy, ix := y+dy-1, xx+dx-1
						if iy >= 0 && iy < 8 && ix >= 0 && ix < 8 {
							row[y*8+xx] = x[channel*64+iy*8+ix]
						}
					}
				}
			}
		}
	}
	y := make([]float32, c.out*64)
	blas32.Gemm(blas.NoTrans, blas.NoTrans, 1,
		blas32.General{Rows: c.out, Cols: k, Stride: k, Data: c.w},
		blas32.General{Rows: k, Cols: 64, Stride: 64, Data: columns},
		0, blas32.General{Rows: c.out, Cols: 64, Stride: 64, Data: y})
	for channel := range c.out {
		for i := range 64 {
			j := channel*64 + i
			y[j] = y[j]*c.scale[channel] + c.bias[channel]
		}
	}
	return y
}

func add(x, y []float32) {
	for i := range x {
		x[i] += y[i]
	}
}
func relu(x []float32) {
	for i, v := range x {
		x[i] = max(v, 0)
	}
}
func gelu(x []float32) {
	for i, v := range x {
		x[i] = float32(float64(v) * 0.5 * (1 + math.Erf(float64(v)/math.Sqrt2)))
	}
}
func softmax(x []float32) {
	m := x[0]
	for _, v := range x {
		m = max(m, v)
	}
	var sum float64
	for i, v := range x {
		x[i] = float32(math.Exp(float64(v - m)))
		sum += float64(x[i])
	}
	for i := range x {
		x[i] /= float32(sum)
	}
}
