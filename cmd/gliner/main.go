// Command gliner runs GLiNER zero-shot named-entity recognition in pure Go.
//
//	go run ./cmd/gliner -labels person,organization,date "Ada Lovelace worked with Charles Babbage in 1843."
//	echo "text" | go run ./cmd/gliner -labels person -json
//
// The model directory is written by scripts/gliner_export.py.
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"strings"
	"time"

	"aqlm-inference/gliner"
)

func main() {
	dir := flag.String("model", "models/gliner/gliner_small-v2.1", "exported model directory")
	labels := flag.String("labels", "person,organization,location,date", "comma-separated entity labels")
	threshold := flag.Float64("threshold", 0.5, "minimum score")
	asJSON := flag.Bool("json", false, "print entities as JSON")
	flag.Parse()

	text := strings.Join(flag.Args(), " ")
	if text == "" {
		b, err := io.ReadAll(os.Stdin)
		if err != nil {
			fail(err)
		}
		text = string(b)
	}
	var ls []string
	for _, l := range strings.Split(*labels, ",") {
		if l = strings.TrimSpace(l); l != "" {
			ls = append(ls, l)
		}
	}

	m, err := gliner.Load(*dir)
	if err != nil {
		fail(err)
	}
	t := time.Now()
	ents, err := m.Predict(text, ls, float32(*threshold))
	if err != nil {
		fail(err)
	}
	if *asJSON {
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		if err := enc.Encode(ents); err != nil {
			fail(err)
		}
		return
	}
	for _, e := range ents {
		fmt.Printf("%-14s %.3f  %q [%d:%d]\n", e.Label, e.Score, e.Text, e.Start, e.End)
	}
	fmt.Fprintf(os.Stderr, "%d entities in %v (simd: %s)\n", len(ents), time.Since(t).Round(time.Microsecond), gliner.SIMD)
}

func fail(err error) {
	fmt.Fprintln(os.Stderr, "gliner:", err)
	os.Exit(1)
}
