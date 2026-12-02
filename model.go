// Package maia2 implements CPU inference for the released Maia2 chess models.
// All model operations run in Go; CGO is not required.
package maia2

import (
	"fmt"
	"math"
	"slices"

	"maia2-go/internal/weights"
)

type transformerBlock struct {
	attnNorm, ffNorm             layerNorm
	qkv, eloQuery, out, ff1, ff2 linear
}

// Model is immutable after Load and safe for concurrent Predict calls.
type Model struct {
	first, last                    conv
	residual                       [5][2]conv
	patch                          linear
	patchNorm, finalNorm, lastNorm layerNorm
	blocks                         [2]transformerBlock
	position, elo                  []float32
	policy, value1, value2         linear
}

// Load accepts an original Maia2 Rapid or Blitz .pt checkpoint, including
// checkpoints with DataParallel's module. prefix. No conversion is needed.
func Load(filename string) (*Model, error) {
	tensors, err := weights.Load(filename)
	if err != nil {
		return nil, err
	}
	return newModel(tensors)
}

func newModel(tensors map[string]weights.Tensor) (*Model, error) {
	var err error
	get := func(name string, shape ...int) []float32 {
		t, ok := tensors[name]
		if !ok || !slices.Equal(t.Shape, shape) {
			if err == nil {
				err = fmt.Errorf("%s: expected shape %v, got %v (present: %t)", name, shape, t.Shape, ok)
			}
			return nil
		}
		return t.Data
	}
	lin := func(name string, in, out int, bias bool) linear {
		l := linear{in: in, out: out, w: get(name+".weight", out, in)}
		if bias {
			l.b = get(name+".bias", out)
		}
		return l
	}
	norm := func(name string) layerNorm { return layerNorm{get(name+".weight", 1024), get(name+".bias", 1024)} }
	convolution := func(cname, bname string, in, out int) conv {
		c := conv{in: in, out: out, w: get(cname+".weight", out, in, 3, 3)}
		gamma, beta := get(bname+".weight", out), get(bname+".bias", out)
		mean, variance := get(bname+".running_mean", out), get(bname+".running_var", out)
		if err != nil {
			return c
		}
		c.scale, c.bias = make([]float32, out), make([]float32, out)
		for i := range out {
			if variance[i] < 0 {
				err = fmt.Errorf("%s: negative variance", bname)
				return c
			}
			c.scale[i] = gamma[i] / float32(math.Sqrt(float64(variance[i])+1e-5))
			c.bias[i] = beta[i] - mean[i]*c.scale[i]
		}
		return c
	}
	m := &Model{}
	m.first = convolution("chess_cnn.conv1", "chess_cnn.bn1", 18, 256)
	for i := range m.residual {
		prefix := fmt.Sprintf("chess_cnn.layers.%d.", i)
		m.residual[i][0] = convolution(prefix+"conv1", prefix+"bn1", 256, 256)
		m.residual[i][1] = convolution(prefix+"conv2", prefix+"bn2", 256, 256)
	}
	m.last = convolution("chess_cnn.conv_last", "chess_cnn.bn_last", 256, 8)
	m.patch, m.patchNorm = lin("to_patch_embedding.0", 64, 1024, true), norm("to_patch_embedding.1")
	m.position = get("pos_embedding", 1, 8, 1024)
	m.elo = get("elo_embedding.weight", 11, 128)
	for i := range m.blocks {
		p := fmt.Sprintf("transformer.elo_layers.%d.", i)
		m.blocks[i] = transformerBlock{
			attnNorm: norm(p + "0.norm"), ffNorm: norm(p + "1.net.0"),
			qkv: lin(p+"0.to_qkv", 1024, 3072, false), eloQuery: lin(p+"0.elo_query", 256, 1024, false),
			out: lin(p+"0.to_out.0", 1024, 1024, true),
			ff1: lin(p+"1.net.1", 1024, 1024, true), ff2: lin(p+"1.net.4", 1024, 1024, true),
		}
	}
	m.finalNorm, m.lastNorm = norm("transformer.norm"), norm("last_ln")
	m.policy, m.value1, m.value2 = lin("fc_1", 1024, 1880, true), lin("fc_3_1", 1024, 128, true), lin("fc_3", 128, 1, true)
	if err != nil {
		return nil, err
	}
	return m, nil
}

func (b transformerBlock) attention(x, elo []float32) []float32 {
	qkv, effect := b.qkv.apply(b.attnNorm.apply(x)), b.eloQuery.apply(elo)
	out := make([]float32, 8*1024)
	for head := range 16 {
		for query := range 8 {
			var scores [8]float32
			for key := range 8 {
				var dot float32
				for d := range 64 {
					j := head*64 + d
					dot += (qkv[query*3072+j] + effect[j]) * qkv[key*3072+1024+j]
				}
				scores[key] = dot / 8
			}
			softmax(scores[:])
			for d := range 64 {
				var v float32
				for key := range 8 {
					v += scores[key] * qkv[key*3072+2048+head*64+d]
				}
				out[query*1024+head*64+d] = v
			}
		}
	}
	return b.out.apply(out)
}

func (m *Model) forward(board []float32, self, opponent int) ([]float32, float32) {
	x := m.first.apply(board)
	relu(x)
	for _, block := range m.residual {
		y := block[0].apply(x)
		relu(y)
		y = block[1].apply(y)
		add(y, x)
		relu(y)
		x = y
	}
	x = m.patchNorm.apply(m.patch.apply(m.last.apply(x)))
	add(x, m.position)
	elo := make([]float32, 256)
	copy(elo, m.elo[self*128:(self+1)*128])
	copy(elo[128:], m.elo[opponent*128:(opponent+1)*128])
	for _, block := range m.blocks {
		add(x, block.attention(x, elo))
		y := block.ff1.apply(block.ffNorm.apply(x))
		gelu(y)
		add(x, block.ff2.apply(y))
	}
	x = m.finalNorm.apply(x)
	pooled := make([]float32, 1024)
	for token := range 8 {
		for i := range 1024 {
			pooled[i] += x[token*1024+i] / 8
		}
	}
	pooled = m.lastNorm.apply(pooled)
	v := m.value1.apply(pooled)
	relu(v)
	return m.policy.apply(pooled), m.value2.apply(v)[0]
}
