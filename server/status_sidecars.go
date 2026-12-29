package server

import (
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/server/modality/loopbackproc"
)

func modalitySidecarStatuses() []api.ModalitySidecarStatus {
	return modalitySidecarStatusesFromRegistry(loopbackproc.DefaultRegistry)
}

func modalitySidecarStatusesFromRegistry(reg *loopbackproc.Registry) []api.ModalitySidecarStatus {
	if reg == nil {
		return nil
	}
	snaps := reg.Snapshots()
	if len(snaps) == 0 {
		return nil
	}
	out := make([]api.ModalitySidecarStatus, 0, len(snaps))
	for _, st := range snaps {
		item := api.ModalitySidecarStatus{
			Name:       st.Name,
			State:      st.State,
			PID:        st.PID,
			BaseURL:    st.BaseURL,
			Generation: st.Generation,
			StartedAt:  st.StartedAt,
			LastUsedAt: st.LastUsedAt,
			EverReady:  st.EverReady,
			LastError:  st.LastError,
		}
		if st.IdleDuration > 0 {
			item.IdleSeconds = st.IdleDuration.Seconds()
		}
		out = append(out, item)
	}
	return out
}
