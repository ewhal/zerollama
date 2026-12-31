package trainingworker

import (
	"context"
	"strings"
	"testing"
)

func TestUnknownTrainingKindRejectedBeforeGPUHandoff(t *testing.T) {
	client := &Client{}
	_, err := client.SubmitTrainingJobDirect(context.Background(), "slep", []byte(`{}`))
	if err == nil || !strings.Contains(err.Error(), "unknown training kind") {
		t.Fatalf("%v", err)
	}
}
