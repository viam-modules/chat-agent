package store

import (
	"context"
	"errors"
	"fmt"
	"time"

	"go.mongodb.org/mongo-driver/v2/bson"
	"go.mongodb.org/mongo-driver/v2/mongo"
	"go.mongodb.org/mongo-driver/v2/mongo/options"

	"github.com/viam-modules/chat-agent/agent/llm"
)

// Mongo is the MongoDB-backed Store. Collections: sessions, messages,
// events (each keyed by session id "sid"), optionally with a prefix so
// several agents can share one database.
type Mongo struct {
	client *mongo.Client
	db     *mongo.Database
	owned  bool

	sessions, messages, events *mongo.Collection
}

// MongoOptions configure NewMongo.
type MongoOptions struct {
	// Database defaults to "agent".
	Database string
	// Prefix is prepended to every collection name (e.g. "chat_").
	Prefix string
	// AppName is reported to the server.
	AppName string
}

// OpenMongo connects to uri.
func OpenMongo(ctx context.Context, uri string, o MongoOptions) (*Mongo, error) {
	opts := options.Client().ApplyURI(uri)
	if o.AppName != "" {
		opts.SetAppName(o.AppName)
	}
	client, err := mongo.Connect(opts)
	if err != nil {
		return nil, err
	}
	pctx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	if err := client.Ping(pctx, nil); err != nil {
		_ = client.Disconnect(ctx)
		return nil, fmt.Errorf("mongo ping: %w", err)
	}
	m, err := NewMongo(ctx, client, o)
	if err != nil {
		_ = client.Disconnect(ctx)
		return nil, err
	}
	m.owned = true
	return m, nil
}

// NewMongo uses an existing client.
func NewMongo(ctx context.Context, client *mongo.Client, o MongoOptions) (*Mongo, error) {
	if o.Database == "" {
		o.Database = "agent"
	}
	d := client.Database(o.Database)
	m := &Mongo{
		client:   client,
		db:       d,
		sessions: d.Collection(o.Prefix + "sessions"),
		messages: d.Collection(o.Prefix + "messages"),
		events:   d.Collection(o.Prefix + "events"),
	}
	idx := []struct {
		c    *mongo.Collection
		keys bson.D
	}{
		{m.messages, bson.D{{Key: "sid", Value: 1}, {Key: "idx", Value: 1}}},
		{m.events, bson.D{{Key: "sid", Value: 1}, {Key: "seq", Value: 1}}},
		{m.sessions, bson.D{{Key: "owner", Value: 1}, {Key: "updated", Value: -1}}},
	}
	for _, i := range idx {
		if _, err := i.c.Indexes().CreateOne(ctx, mongo.IndexModel{Keys: i.keys}); err != nil {
			return nil, fmt.Errorf("create index: %w", err)
		}
	}
	return m, nil
}

// Database is the underlying database.
func (m *Mongo) Database() *mongo.Database { return m.db }

// Client is the underlying client.
func (m *Mongo) Client() *mongo.Client { return m.client }

func (m *Mongo) Close(ctx context.Context) error {
	if m.owned {
		return m.client.Disconnect(ctx)
	}
	return nil
}

func (m *Mongo) PutSession(ctx context.Context, s *Session) error {
	_, err := m.sessions.ReplaceOne(ctx, bson.M{"_id": s.ID}, s, options.Replace().SetUpsert(true))
	return err
}

func (m *Mongo) GetSession(ctx context.Context, id string) (*Session, error) {
	var s Session
	err := m.sessions.FindOne(ctx, bson.M{"_id": id}).Decode(&s)
	if errors.Is(err, mongo.ErrNoDocuments) {
		return nil, ErrNotFound
	}
	if err != nil {
		return nil, err
	}
	return &s, nil
}

func (m *Mongo) ListSessions(ctx context.Context, f ListFilter) ([]*Session, error) {
	q := bson.M{}
	if f.Owner != "" {
		q["owner"] = f.Owner
	}
	opts := options.Find().SetSort(bson.D{{Key: "updated", Value: -1}}).SetProjection(bson.M{"summary": 0, "instructions": 0})
	if f.Limit > 0 {
		opts.SetLimit(int64(f.Limit))
	}
	cur, err := m.sessions.Find(ctx, q, opts)
	if err != nil {
		return nil, err
	}
	var out []*Session
	if err := cur.All(ctx, &out); err != nil {
		return nil, err
	}
	return out, nil
}

func (m *Mongo) DeleteSession(ctx context.Context, id string) error {
	for _, c := range []*mongo.Collection{m.messages, m.events} {
		if _, err := c.DeleteMany(ctx, bson.M{"sid": id}); err != nil {
			return err
		}
	}
	_, err := m.sessions.DeleteOne(ctx, bson.M{"_id": id})
	return err
}

type msgDoc struct {
	ID  string      `bson:"_id"`
	SID string      `bson:"sid"`
	Idx int         `bson:"idx"`
	Msg llm.Message `bson:"msg"`
}

func (m *Mongo) AppendMessages(ctx context.Context, id string, start int, msgs []llm.Message) error {
	if len(msgs) == 0 {
		return nil
	}
	models := make([]mongo.WriteModel, len(msgs))
	for i, msg := range msgs {
		d := msgDoc{ID: fmt.Sprintf("%s/%08d", id, start+i), SID: id, Idx: start + i, Msg: msg}
		models[i] = mongo.NewReplaceOneModel().SetFilter(bson.M{"_id": d.ID}).SetReplacement(d).SetUpsert(true)
	}
	_, err := m.messages.BulkWrite(ctx, models, options.BulkWrite().SetOrdered(false))
	return err
}

func (m *Mongo) LoadMessages(ctx context.Context, id string) ([]llm.Message, error) {
	cur, err := m.messages.Find(ctx, bson.M{"sid": id}, options.Find().SetSort(bson.D{{Key: "idx", Value: 1}}))
	if err != nil {
		return nil, err
	}
	var docs []msgDoc
	if err := cur.All(ctx, &docs); err != nil {
		return nil, err
	}
	out := make([]llm.Message, len(docs))
	for i, d := range docs {
		out[i] = d.Msg
	}
	return out, nil
}

// TruncateMessages implements Editor.
func (m *Mongo) TruncateMessages(ctx context.Context, id string, n int) error {
	_, err := m.messages.DeleteMany(ctx, bson.M{"sid": id, "idx": bson.M{"$gte": n}})
	return err
}

// DeleteEvents implements Editor.
func (m *Mongo) DeleteEvents(ctx context.Context, id string, seqs []int64) error {
	if len(seqs) == 0 {
		return nil
	}
	_, err := m.events.DeleteMany(ctx, bson.M{"sid": id, "seq": bson.M{"$in": seqs}})
	return err
}

type eventDoc struct {
	SID   string `bson:"sid"`
	Event `bson:",inline"`
}

func (m *Mongo) AppendEvents(ctx context.Context, id string, evs []Event) error {
	if len(evs) == 0 {
		return nil
	}
	docs := make([]any, len(evs))
	for i, e := range evs {
		docs[i] = eventDoc{SID: id, Event: e}
	}
	_, err := m.events.InsertMany(ctx, docs)
	return err
}

func (m *Mongo) ReadEvents(ctx context.Context, id string, after int64, limit int) ([]Event, error) {
	opts := options.Find().SetSort(bson.D{{Key: "seq", Value: 1}})
	if limit > 0 {
		opts.SetLimit(int64(limit))
	}
	cur, err := m.events.Find(ctx, bson.M{"sid": id, "seq": bson.M{"$gt": after}}, opts)
	if err != nil {
		return nil, err
	}
	var docs []eventDoc
	if err := cur.All(ctx, &docs); err != nil {
		return nil, err
	}
	out := make([]Event, len(docs))
	for i, d := range docs {
		out[i] = d.Event
	}
	return out, nil
}
