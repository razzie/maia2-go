package httpapi

import (
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	maia2 "maia2-go"
)

type predictFunc func(string, int, int) (*maia2.Prediction, error)

func (f predictFunc) Predict(fen string, self, opponent int) (*maia2.Prediction, error) {
	return f(fen, self, opponent)
}

func TestRequests(t *testing.T) {
	handler := New(predictFunc(func(fen string, self, opponent int) (*maia2.Prediction, error) {
		if fen != maia2.StartFEN {
			return nil, errors.New("invalid FEN")
		}
		if self != 1500 || opponent != 1500 {
			t.Errorf("wrong default ratings: %d/%d", self, opponent)
		}
		return &maia2.Prediction{Moves: []maia2.Move{{UCI: "e2e4", Probability: 1}}}, nil
	}))
	for _, tc := range []struct {
		method, path, body string
		status             int
	}{
		{"GET", "/healthz", "", 200},
		{"POST", "/predict", `{"fen":"` + maia2.StartFEN + `"}`, 200},
		{"POST", "/predict", `{"fen":"invalid"}`, 400},
		{"POST", "/predict", `{`, 400},
		{"POST", "/predict", `{"unknown":true}`, 400},
		{"POST", "/predict", `{} {}`, 400},
		{"POST", "/predict", `{"elo_self":1.5}`, 400},
		{"POST", "/predict", strings.Repeat("x", 4097), 400},
		{"GET", "/predict", "", 405},
	} {
		recorder := httptest.NewRecorder()
		handler.ServeHTTP(recorder, httptest.NewRequest(tc.method, tc.path, strings.NewReader(tc.body)))
		if recorder.Code != tc.status {
			t.Errorf("%s %s %q: got %d, want %d", tc.method, tc.path, tc.body[:min(len(tc.body), 80)], recorder.Code, tc.status)
		}
		if tc.status != http.StatusMethodNotAllowed && recorder.Header().Get("Content-Type") != "application/json" {
			t.Error("response is not JSON")
		}
	}
}

func TestBusy(t *testing.T) {
	started, release, done := make(chan struct{}), make(chan struct{}), make(chan struct{})
	handler := New(predictFunc(func(string, int, int) (*maia2.Prediction, error) {
		close(started)
		<-release
		return &maia2.Prediction{}, nil
	}))
	defer func() { close(release); <-done }()
	go func() {
		defer close(done)
		handler.ServeHTTP(httptest.NewRecorder(), httptest.NewRequest("POST", "/predict", strings.NewReader(`{}`)))
	}()
	<-started
	recorder := httptest.NewRecorder()
	handler.ServeHTTP(recorder, httptest.NewRequest("POST", "/predict", strings.NewReader(`{}`)))
	if recorder.Code != http.StatusServiceUnavailable || recorder.Header().Get("Retry-After") != "1" {
		t.Fatal("concurrent inference was not rejected")
	}
}
