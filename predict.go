package maia2

import (
	"fmt"
	"math"
	"sort"
	"strings"

	"github.com/notnil/chess"
)

const StartFEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

type Move struct {
	UCI         string  `json:"uci"`
	Probability float32 `json:"probability"`
}

type Prediction struct {
	Moves                   []Move  `json:"moves"`
	WhiteExpectedScore      float32 `json:"white_expected_score"`
	SideToMoveExpectedScore float32 `json:"side_to_move_expected_score"`
}

// Predict returns all legal moves ranked by probability. Elo refers to the
// side to move and its opponent, regardless of color. All ratings below 1100
// share one category, followed by 100-point categories and a >=2000 category.
// These are conditioning inputs, not calibrated playing strengths. Scores are expected
// game scores (win=1, draw=0.5, loss=0), rather than win probabilities.
func (m *Model) Predict(fen string, eloSelf, eloOpponent int) (*Prediction, error) {
	if eloSelf < 0 || eloOpponent < 0 {
		return nil, fmt.Errorf("Elo must be non-negative")
	}
	board, moves, black, err := encode(fen)
	if err != nil {
		return nil, err
	}
	logits, value := m.forward(board, eloCategory(eloSelf), eloCategory(eloOpponent))
	legal := make([]float32, len(moves))
	for i, move := range moves {
		uci := move
		if black {
			uci = mirrorMove(uci)
		}
		idx, ok := moveIndices[uci]
		if !ok {
			return nil, fmt.Errorf("legal move %s is absent from Maia2 vocabulary", uci)
		}
		legal[i] = logits[idx]
	}
	softmax(legal)
	result := &Prediction{Moves: make([]Move, len(moves)), SideToMoveExpectedScore: min(max(value/2+0.5, 0), 1)}
	result.WhiteExpectedScore = result.SideToMoveExpectedScore
	if black {
		result.WhiteExpectedScore = 1 - result.WhiteExpectedScore
	}
	if math.IsNaN(float64(value)) || math.IsInf(float64(value), 0) {
		return nil, fmt.Errorf("non-finite model value")
	}
	for i, move := range moves {
		if math.IsNaN(float64(legal[i])) || math.IsInf(float64(legal[i]), 0) {
			return nil, fmt.Errorf("non-finite model probability")
		}
		result.Moves[i] = Move{move, legal[i]}
	}
	sort.Slice(result.Moves, func(i, j int) bool {
		if result.Moves[i].Probability == result.Moves[j].Probability {
			return result.Moves[i].UCI < result.Moves[j].UCI
		}
		return result.Moves[i].Probability > result.Moves[j].Probability
	})
	return result, nil
}

func eloCategory(elo int) int { return min(max((elo-1000)/100, 0), 10) }

func mirrorMove(move string) string {
	b := []byte(move)
	b[1], b[3] = '9'-b[1]+'0', '9'-b[3]+'0'
	return string(b)
}

func encode(fen string) ([]float32, []string, bool, error) {
	if len(fen) > 256 || len(strings.Fields(fen)) != 6 {
		return nil, nil, false, fmt.Errorf("expected a six-field FEN")
	}
	option, err := chess.FEN(fen)
	if err != nil {
		return nil, nil, false, fmt.Errorf("invalid FEN: %w", err)
	}
	pos := chess.NewGame(option).Position()
	black := pos.Turn() == chess.Black
	x := make([]float32, 18*64)
	kings := [2]int{}
	for square, piece := range pos.Board().SquareMap() {
		sq, color := int(square), piece.Color()
		if piece.Type() == chess.King {
			if color == chess.White {
				kings[0]++
			} else {
				kings[1]++
			}
		}
		if black {
			sq ^= 56
			color = color.Other()
		}
		channel := strings.Index("pnbrqk", piece.Type().String())
		if color == chess.Black {
			channel += 6
		}
		x[channel*64+sq] = 1
	}
	if kings != [2]int{1, 1} {
		return nil, nil, false, fmt.Errorf("FEN must contain exactly one king per side")
	}
	for i := 12 * 64; i < 13*64; i++ {
		x[i] = 1
	}
	colors := []chess.Color{chess.White, chess.Black}
	var cleanedRights strings.Builder
	if black {
		colors[0], colors[1] = colors[1], colors[0]
	}
	for ci, color := range colors {
		for si, side := range []chess.Side{chess.KingSide, chess.QueenSide} {
			// python-chess cleans castling rights when the king or rook is absent.
			rank := chess.Rank1
			if color == chess.Black {
				rank = chess.Rank8
			}
			file := chess.FileH
			if side == chess.QueenSide {
				file = chess.FileA
			}
			valid := pos.Board().Piece(chess.NewSquare(chess.FileE, rank)) == chess.NewPiece(chess.King, color) &&
				pos.Board().Piece(chess.NewSquare(file, rank)) == chess.NewPiece(chess.Rook, color)
			if pos.CastleRights().CanCastle(color, side) && valid {
				label := byte('K')
				if side == chess.QueenSide {
					label = 'Q'
				}
				if color == chess.Black {
					label += 'a' - 'A'
				}
				cleanedRights.WriteByte(label)
				for i := range 64 {
					x[(13+ci*2+si)*64+i] = 1
				}
			}
		}
	}
	// Clean rights before generating moves too: some FENs retain rights for
	// missing rooks, and the chess library otherwise generates phantom castles.
	rights := cleanedRights.String()
	if rights == "" {
		rights = "-"
	}
	fields := strings.Fields(fen)
	if rights != fields[2] {
		fields[2] = rights
		option, err = chess.FEN(strings.Join(fields, " "))
		if err != nil {
			return nil, nil, false, fmt.Errorf("invalid FEN: %w", err)
		}
		pos = chess.NewGame(option).Position()
	}
	if ep := pos.EnPassantSquare(); ep != chess.NoSquare {
		sq := int(ep)
		if black {
			sq ^= 56
		}
		x[17*64+sq] = 1
	}
	moves := pos.ValidMoves()
	if len(moves) == 0 {
		return nil, nil, false, fmt.Errorf("position has no legal moves (checkmate or stalemate)")
	}
	uci := make([]string, len(moves))
	for i, move := range moves {
		uci[i] = (chess.UCINotation{}).Encode(pos, move)
	}
	return x, uci, black, nil
}

// python-chess scans attack destinations in descending square order, queen
// first then knight, for each source square in ascending order.
func vocabulary() []string {
	moves := make([]string, 0, 1880)
	square := func(sq int) string { return string([]byte{byte('a' + sq%8), byte('1' + sq/8)}) }
	abs := func(i int) int { return max(i, -i) }
	for from := range 64 {
		for kind := range 2 {
			for to := 63; to >= 0; to-- {
				dx, dy := abs(from%8-to%8), abs(from/8-to/8)
				queen := from != to && (dx == 0 || dy == 0 || dx == dy)
				knight := dx*dy == 2
				if kind == 0 && queen || kind == 1 && knight {
					moves = append(moves, square(from)+square(to))
				}
			}
		}
	}
	for file := range 8 {
		for _, target := range []int{file, file - 1, file + 1} {
			if target < 0 || target > 7 {
				continue
			}
			for _, piece := range "qrbn" {
				moves = append(moves, square(48+file)+square(56+target)+string(piece))
			}
		}
	}
	return moves
}

var moveIndices = func() map[string]int {
	indices := make(map[string]int, 1880)
	for i, move := range vocabulary() {
		indices[move] = i
	}
	return indices
}()
