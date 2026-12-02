package maia2

import (
	"context"

	"maia2-go/internal/weights"
)

// Download verifies a cached checkpoint or downloads the original released
// model ("rapid" or "blitz") into directory, returning its filename.
// Load and Predict never download anything automatically.
func Download(ctx context.Context, kind, directory string) (string, error) {
	return weights.Download(ctx, kind, directory)
}
