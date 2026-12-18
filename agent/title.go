package agent

import (
	"context"
	"strings"
	"time"
	"unicode"

	"github.com/viam-modules/chat-agent/agent/llm"
	"github.com/viam-modules/chat-agent/agent/store"
)

const defaultTitlePrompt = `Write a short title, 2 to 6 words, for the conversation above, the way someone would label it in a list of their chats. Name its subject; use the conversation's language. Reply with the title only: no quotes, no "Title:", no period at the end.`

const (
	maxTitleRunes = 80
	// retitleTurns is when the model names a conversation a second time:
	// the first exchange often doesn't show where it's going.
	retitleTurns = 3
	// titleTranscriptChars bounds what the title call reads.
	titleTranscriptChars = 8000
	titleTimeout         = 3 * time.Minute
)

// CleanTitle trims a title to one line of at most 80 characters.
func CleanTitle(t string) string {
	t = strings.Join(strings.Fields(t), " ")
	if r := []rune(t); len(r) > maxTitleRunes {
		t = strings.TrimSpace(string(r[:maxTitleRunes-1])) + "…"
	}
	return t
}

func placeholderTitle(firstMessage string) string { return CleanTitle(firstMessage) }

// cleanModelTitle takes the title out of a model's reply: the first
// non-empty line, without quotes, markdown, a "Title:" label, or a final
// period.
func cleanModelTitle(reply string) string {
	line := ""
	for l := range strings.SplitSeq(reply, "\n") {
		if l = strings.TrimSpace(l); l != "" {
			line = l
			break
		}
	}
	line = strings.TrimLeft(line, "#*-_ ")
	if i := strings.Index(line, ":"); i >= 0 && strings.EqualFold(strings.TrimSpace(strings.Trim(line[:i], "*_ ")), "title") {
		line = line[i+1:]
	}
	line = strings.TrimFunc(line, func(r rune) bool {
		return unicode.IsSpace(r) || strings.ContainsRune("\"'`*_“”‘’«»", r)
	})
	line = strings.TrimRight(line, ".。 ")
	return CleanTitle(line)
}

// userTurnsLocked counts the user's messages.
func (s *Session) userTurnsLocked() int {
	n := 0
	for _, m := range s.msgs {
		if m.Role == llm.RoleUser {
			n++
		}
	}
	return n
}

// needsTitleLocked reports whether the model should (re)name the session.
func (s *Session) needsTitleLocked() bool {
	if s.doc.TitleSource == store.TitleUser {
		return false
	}
	n := s.userTurnsLocked()
	switch {
	case n == 0:
		return false
	case s.doc.TitleSource != store.TitleAuto || s.doc.TitleTurns == 0:
		return true
	default:
		return s.doc.TitleTurns < retitleTurns && n >= retitleTurns
	}
}

// startAutoTitleLocked names the session in the background if it needs a
// title (or always, with force, unless the user set one).
func (s *Session) startAutoTitleLocked(cfg *Config, force bool) {
	if !cfg.AutoTitle || s.titling || s.doc.TitleSource == store.TitleUser {
		return
	}
	if !force && !s.needsTitleLocked() {
		return
	}
	if s.userTurnsLocked() == 0 {
		return
	}
	s.titling = true
	model := s.model
	turns := s.userTurnsLocked()
	transcript := titleTranscript(s.msgs)
	go func() {
		defer func() {
			s.mu.Lock()
			s.titling = false
			s.mu.Unlock()
		}()
		ctx, cancel := context.WithTimeout(context.Background(), titleTimeout)
		defer cancel()
		title, usage, err := generateTitle(ctx, cfg, model, transcript)
		if err != nil {
			cfg.Logf("agent: naming session %s: %v", s.ID(), err)
			return
		}
		s.mu.Lock()
		defer s.mu.Unlock()
		s.doc.Usage.Add(usage)
		// The user may have named it while the model was working.
		if title == "" || s.doc.TitleSource == store.TitleUser {
			return
		}
		s.doc.Title = title
		s.doc.TitleSource = store.TitleAuto
		s.doc.TitleTurns = turns
		s.emitLocked(EvTitle, map[string]any{"title": title, "source": store.TitleAuto})
		s.checkpointLocked()
	}()
}

func generateTitle(ctx context.Context, cfg *Config, model *Model, transcript string) (string, llm.Usage, error) {
	maxTokens := model.Config.MaxTokens
	if maxTokens <= 0 || maxTokens > 4096 {
		// Enough for a thinking model to think briefly first.
		maxTokens = 4096
	}
	resp, err := model.Client.Chat(ctx, &llm.Request{
		Model:         model.Config.Model,
		System:        "You name conversations between a user and an assistant.",
		Messages:      []llm.Message{{Role: llm.RoleUser, Content: transcript + "\n\n" + cfg.TitlePrompt}},
		MaxTokens:     maxTokens,
		ContextWindow: model.Config.ContextWindow,
	}, nil)
	if err != nil {
		return "", llm.Usage{}, err
	}
	return cleanModelTitle(resp.Message.Content), resp.Usage, nil
}

// titleTranscript is the start of the conversation's text (no tool
// calls), which is what a title is about.
func titleTranscript(msgs []llm.Message) string {
	var b strings.Builder
	b.WriteString("Conversation:\n")
	for _, m := range msgs {
		var who string
		switch m.Role {
		case llm.RoleUser:
			who = "User"
		case llm.RoleAssistant:
			who = "Assistant"
		default:
			continue
		}
		text := strings.TrimSpace(m.Content)
		if text == "" {
			continue
		}
		p := "\n[" + who + "]\n" + Clip(text, 1500) + "\n"
		if b.Len()+len(p) > titleTranscriptChars {
			break
		}
		b.WriteString(p)
	}
	return b.String()
}

// SetTitle names the session. A non-empty title is the user's: automatic
// titling never replaces it. An empty title hands naming back to the
// model, which renames the session now if it has any messages.
func (s *Session) SetTitle(title string) string {
	cfg := s.mgr.Config()
	title = CleanTitle(title)
	s.mu.Lock()
	defer s.mu.Unlock()
	if title != "" {
		s.doc.Title = title
		s.doc.TitleSource = store.TitleUser
		s.doc.TitleTurns = 0
	} else {
		s.doc.TitleSource = ""
		s.doc.TitleTurns = 0
		if s.doc.Title == "" {
			for _, m := range s.msgs {
				if m.Role == llm.RoleUser {
					s.doc.Title = placeholderTitle(m.Content)
					break
				}
			}
		}
	}
	s.emitLocked(EvTitle, map[string]any{"title": s.doc.Title, "source": s.doc.TitleSource})
	s.checkpointLocked()
	if title == "" && !s.running {
		s.startAutoTitleLocked(&cfg, true)
	}
	return s.doc.Title
}
