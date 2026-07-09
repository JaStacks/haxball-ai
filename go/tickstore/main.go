package main

import (
	"database/sql"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/gorilla/websocket"
	_ "modernc.org/sqlite"
)

var upgrader = websocket.Upgrader{
	CheckOrigin: func(r *http.Request) bool { return true },
}

type tickRow struct {
	SessionID   string
	Episode     int
	TickID      int
	Payload     string
	RewardTotal float64
}

type Store struct {
	db *sql.DB
	ch chan tickRow
	wg sync.WaitGroup
}

func openStore(dbPath string) (*Store, error) {
	if err := os.MkdirAll(filepath.Dir(dbPath), 0o755); err != nil && !os.IsExist(err) {
		return nil, err
	}
	db, err := sql.Open("sqlite", dbPath+"?_pragma=journal_mode(WAL)&_pragma=synchronous(NORMAL)")
	if err != nil {
		return nil, err
	}
	schema := `
CREATE TABLE IF NOT EXISTS sessions (
  id TEXT PRIMARY KEY,
  started_at TEXT NOT NULL,
  bot_team INTEGER
);
CREATE TABLE IF NOT EXISTS ticks (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  session_id TEXT NOT NULL,
  episode INTEGER NOT NULL,
  tick_id INTEGER NOT NULL,
  payload TEXT NOT NULL,
  reward_total REAL NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_ticks_reward ON ticks(reward_total);
CREATE INDEX IF NOT EXISTS idx_ticks_session ON ticks(session_id);
`
	if _, err := db.Exec(schema); err != nil {
		return nil, err
	}
	s := &Store{db: db, ch: make(chan tickRow, 4096)}
	s.wg.Add(1)
	go s.writer()
	return s, nil
}

func (s *Store) writer() {
	defer s.wg.Done()
	batch := make([]tickRow, 0, 128)
	flush := func() {
		if len(batch) == 0 {
			return
		}
		tx, err := s.db.Begin()
		if err != nil {
			log.Printf("batch begin: %v", err)
			return
		}
		stmt, err := tx.Prepare(`INSERT INTO ticks (session_id, episode, tick_id, payload, reward_total, created_at) VALUES (?, ?, ?, ?, ?, ?)`)
		if err != nil {
			_ = tx.Rollback()
			log.Printf("prepare: %v", err)
			return
		}
		now := time.Now().UTC().Format(time.RFC3339Nano)
		for _, row := range batch {
			if _, err := stmt.Exec(row.SessionID, row.Episode, row.TickID, row.Payload, row.RewardTotal, now); err != nil {
				log.Printf("insert: %v", err)
			}
		}
		_ = stmt.Close()
		if err := tx.Commit(); err != nil {
			log.Printf("commit: %v", err)
		}
		batch = batch[:0]
	}
	ticker := time.NewTicker(100 * time.Millisecond)
	defer ticker.Stop()
	for {
		select {
		case row, ok := <-s.ch:
			if !ok {
				flush()
				return
			}
			batch = append(batch, row)
			if len(batch) >= 128 {
				flush()
			}
		case <-ticker.C:
			flush()
		}
	}
}

func (s *Store) Close() {
	close(s.ch)
	s.wg.Wait()
	_ = s.db.Close()
}

func rewardTotal(msg map[string]any) float64 {
	rewards, ok := msg["rewards"].(map[string]any)
	if !ok {
		return 0
	}
	switch v := rewards["total"].(type) {
	case float64:
		return v
	case json.Number:
		f, _ := v.Float64()
		return f
	default:
		return 0
	}
}

func (s *Store) ingest(msg map[string]any) {
	kind, _ := msg["type"].(string)
	sessionID, _ := msg["session_id"].(string)
	if sessionID == "" {
		sessionID = "default"
	}
	switch kind {
	case "session_start":
		botTeam := 2
		if v, ok := msg["bot_team"].(float64); ok {
			botTeam = int(v)
		}
		_, _ = s.db.Exec(
			`INSERT OR IGNORE INTO sessions (id, started_at, bot_team) VALUES (?, ?, ?)`,
			sessionID,
			time.Now().UTC().Format(time.RFC3339Nano),
			botTeam,
		)
	case "tick":
		raw, err := json.Marshal(msg)
		if err != nil {
			return
		}
		episode := int(num(msg["episode"]))
		tickID := int(num(msg["tick_id"]))
		s.ch <- tickRow{
			SessionID:   sessionID,
			Episode:     episode,
			TickID:      tickID,
			Payload:     string(raw),
			RewardTotal: rewardTotal(msg),
		}
	}
}

func num(v any) float64 {
	switch t := v.(type) {
	case float64:
		return t
	case json.Number:
		f, _ := t.Float64()
		return f
	default:
		return 0
	}
}

func (s *Store) export(outPath string, minReward float64) (int, error) {
	if err := os.MkdirAll(filepath.Dir(outPath), 0o755); err != nil && filepath.Dir(outPath) != "." {
		return 0, err
	}
	f, err := os.Create(outPath)
	if err != nil {
		return 0, err
	}
	defer f.Close()

	rows, err := s.db.Query(`SELECT payload FROM ticks WHERE reward_total >= ? ORDER BY id`, minReward)
	if err != nil {
		return 0, err
	}
	defer rows.Close()

	count := 0
	for rows.Next() {
		var payload string
		if err := rows.Scan(&payload); err != nil {
			return count, err
		}
		var msg map[string]any
		if err := json.Unmarshal([]byte(payload), &msg); err != nil {
			continue
		}
		msg["type"] = "tick"
		line, err := json.Marshal(msg)
		if err != nil {
			continue
		}
		if _, err := f.Write(append(line, '\n')); err != nil {
			return count, err
		}
		count++
	}
	return count, rows.Err()
}

func serve(addr, dbPath string) error {
	store, err := openStore(dbPath)
	if err != nil {
		return err
	}
	defer store.Close()

	mux := http.NewServeMux()
	mux.HandleFunc("/ingest", func(w http.ResponseWriter, r *http.Request) {
		conn, err := upgrader.Upgrade(w, r, nil)
		if err != nil {
			return
		}
		defer conn.Close()
		for {
			_, data, err := conn.ReadMessage()
			if err != nil {
				return
			}
			var msg map[string]any
			if err := json.Unmarshal(data, &msg); err != nil {
				continue
			}
			store.ingest(msg)
		}
	})
	mux.HandleFunc("/health", func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("ok"))
	})

	log.Printf("tick store listening on %s (db=%s)", addr, dbPath)
	return http.ListenAndServe(addr, mux)
}

func main() {
	if len(os.Args) < 2 {
		fmt.Println("usage: tickstore serve|export")
		os.Exit(1)
	}
	switch os.Args[1] {
	case "serve":
		fs := flag.NewFlagSet("serve", flag.ExitOnError)
		addr := fs.String("addr", ":9000", "listen address")
		db := fs.String("db", "data/ticks.db", "sqlite database path")
		_ = fs.Parse(os.Args[2:])
		if err := serve(*addr, *db); err != nil {
			log.Fatal(err)
		}
	case "export":
		fs := flag.NewFlagSet("export", flag.ExitOnError)
		db := fs.String("db", "data/ticks.db", "sqlite database path")
		out := fs.String("out", "recordings/shaped_export.jsonl", "output jsonl")
		minReward := fs.Float64("min-reward", 0.0, "minimum reward_total")
		_ = fs.Parse(os.Args[2:])
		store, err := openStore(*db)
		if err != nil {
			log.Fatal(err)
		}
		defer store.Close()
		// drain writer briefly
		time.Sleep(150 * time.Millisecond)
		n, err := store.export(*out, *minReward)
		if err != nil {
			log.Fatal(err)
		}
		log.Printf("exported %d ticks -> %s", n, *out)
	default:
		if strings.HasPrefix(os.Args[1], "-") {
			log.Fatal("unknown command")
		}
		log.Fatalf("unknown command: %s", os.Args[1])
	}
}
