package maia2_test

import (
	"context"
	"fmt"

	maia2 "maia2-go"
)

func ExampleModel_Predict() {
	model, err := maia2.Load("models/rapid_model.pt")
	if err != nil {
		fmt.Println(err)
		return
	}
	// On the bot's turn, eloSelf is the bot's rating and eloOpponent is the
	// human's rating. 1000 selects Maia2's lowest (<1100) category.
	prediction, err := model.Predict(maia2.StartFEN, 1000, 1500)
	if err != nil {
		fmt.Println(err)
		return
	}
	move, err := prediction.Sample()
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(move.UCI)
}

func ExampleDownload() {
	filename, err := maia2.Download(context.Background(), "rapid", "models")
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(filename)
}

func ExamplePrediction_Sample() {
	prediction := &maia2.Prediction{Moves: []maia2.Move{{UCI: "e2e4", Probability: 1}}}
	move, err := prediction.Sample()
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(move.UCI)
	// Output: e2e4
}

func ExamplePrediction_SampleWithOptions() {
	prediction := &maia2.Prediction{Moves: []maia2.Move{
		{UCI: "e2e4", Probability: 0.6},
		{UCI: "d2d4", Probability: 0.4},
	}}
	move, err := prediction.SampleWithOptions(maia2.SamplingOptions{
		Temperature: 2, TopK: 5, TopP: 0.85,
	})
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(move.UCI)
}
