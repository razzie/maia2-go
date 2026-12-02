package weights

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"time"
)

type asset struct{ id, sha string }

// Published in CSSLab/maia2's maia2/model.py.
var assets = map[string]asset{
	"rapid": {"1gbC1-c7c0EQOPPAVpGWubezeEW8grVwc", "65aae8465eed5e65df66a24ea7370715579f9e5435098d06fe18bdb1e267e997"},
	"blitz": {"1X-Z4J3PX3MQFJoa8gRt3aL8CIH0PWoyt", "5090d5d0d49dc29787c08d13febbed5b2da81a18c2ddcd8a90070cd3b43c44b2"},
}

// Download verifies an existing checkpoint, or downloads and atomically installs
// the published original. The network is only used by this explicit operation.
func Download(ctx context.Context, kind, directory string) (string, error) {
	a, ok := assets[kind]
	if !ok {
		return "", fmt.Errorf("model type must be rapid or blitz")
	}
	if err := os.MkdirAll(directory, 0755); err != nil {
		return "", err
	}
	filename := filepath.Join(directory, kind+"_model.pt")
	if f, err := os.Open(filename); err == nil {
		h := sha256.New()
		_, copyErr := io.Copy(h, f)
		closeErr := f.Close()
		if copyErr != nil {
			return "", copyErr
		}
		if closeErr != nil {
			return "", closeErr
		}
		if hex.EncodeToString(h.Sum(nil)) != a.sha {
			return "", fmt.Errorf("checksum mismatch for %s; remove or move it before downloading again", filename)
		}
		return filename, nil
	} else if !os.IsNotExist(err) {
		return "", err
	}
	url := "https://drive.usercontent.google.com/download?export=download&confirm=t&id=" + a.id
	client := &http.Client{Timeout: 15 * time.Minute}
	if err := download(ctx, client, url, filename, a.sha); err != nil {
		return "", err
	}
	return filename, nil
}

func download(ctx context.Context, client *http.Client, url, filename, expectedSHA string) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return err
	}
	resp, err := client.Do(req)
	if err != nil {
		return fmt.Errorf("download model: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("download model: HTTP %s", resp.Status)
	}
	f, err := os.CreateTemp(filepath.Dir(filename), ".maia2-*.part")
	if err != nil {
		return err
	}
	defer os.Remove(f.Name())
	defer f.Close()
	h := sha256.New()
	const limit = 512 << 20
	n, err := io.Copy(io.MultiWriter(f, h), io.LimitReader(resp.Body, limit+1))
	if err != nil {
		return err
	}
	if n > limit {
		return fmt.Errorf("checkpoint exceeds 512 MiB")
	}
	if hex.EncodeToString(h.Sum(nil)) != expectedSHA {
		return fmt.Errorf("download checksum mismatch (Google Drive may have returned a quota or confirmation page); expected %s", expectedSHA)
	}
	if err := f.Chmod(0644); err != nil {
		return err
	}
	if err := f.Sync(); err != nil {
		return err
	}
	if err := f.Close(); err != nil {
		return err
	}
	return os.Rename(f.Name(), filename)
}
