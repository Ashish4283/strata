// Creative4AI Strata for Node.js. Every async method has a Sync twin (getSync, searchSync, kv.setSync, ...).
export type Doc = Record<string, unknown>;
export type Where = Record<string, unknown | [string, unknown]> | { path: string; op: string; value: unknown }[];
export interface Row { id: number; doc: Doc }
export interface Hit { id: number; score: number; doc: Doc }
export interface SearchOptions { k?: number; path?: string; mode?: 'hybrid' | 'keyword' | 'semantic'; vector?: number[]; vectorPath?: string; where?: Where; minScore?: number }
export type Write = { op: 'insert'; coll: string; doc: Doc } | { op: 'update'; coll: string; id: number; doc: Doc } | { op: 'delete'; coll: string; id: number };
export interface Tx { insert(coll: string, doc: Doc): void; update(coll: string, id: number, doc: Doc): void; delete(coll: string, id: number): void }
export class StrataError extends Error { status: number }

export class KV {
  command(...args: unknown[]): Promise<unknown>; commandSync(...args: unknown[]): unknown;
  get(key: string): Promise<string | null>; getSync(key: string): string | null;
  set(key: string, value: unknown, opts?: { ex?: number; px?: number }): Promise<void>; setSync(key: string, value: unknown, opts?: { ex?: number; px?: number }): void;
  incr(key: string, by?: number): Promise<number>; incrSync(key: string, by?: number): number;
  del(...keys: string[]): Promise<number>; delSync(...keys: string[]): number;
  expire(key: string, seconds: number): Promise<boolean>; expireSync(key: string, seconds: number): boolean;
  ttl(key: string): Promise<number>; ttlSync(key: string): number;
  keys(pattern?: string): Promise<string[]>; keysSync(pattern?: string): string[];
  lpush(key: string, ...values: unknown[]): Promise<number>; lpushSync(key: string, ...values: unknown[]): number;
  rpush(key: string, ...values: unknown[]): Promise<number>; rpushSync(key: string, ...values: unknown[]): number;
  lpop(key: string): Promise<string | null>; lpopSync(key: string): string | null;
  lrange(key: string, start?: number, stop?: number): Promise<string[]>; lrangeSync(key: string, start?: number, stop?: number): string[];
  hset(key: string, fields: Record<string, unknown>): Promise<number>; hsetSync(key: string, fields: Record<string, unknown>): number;
  hget(key: string, field: string): Promise<string | null>; hgetSync(key: string, field: string): string | null;
  hgetall(key: string): Promise<Record<string, string>>; hgetallSync(key: string): Record<string, string>;
  save(): Promise<void>; saveSync(): void;
}

export class Strata {
  readonly dir: string;
  readonly kv: KV;
  insert(coll: string, doc: Doc): Promise<number>; insert(coll: string, docs: Doc[]): Promise<number[]>;
  insertSync(coll: string, doc: Doc): number; insertSync(coll: string, docs: Doc[]): number[];
  get(coll: string, id: number): Promise<Doc | null>; getSync(coll: string, id: number): Doc | null;
  update(coll: string, id: number, doc: Doc): Promise<void>; updateSync(coll: string, id: number, doc: Doc): void;
  delete(coll: string, id: number): Promise<boolean>; deleteSync(coll: string, id: number): boolean;
  find(coll: string, where?: Where, opts?: { limit?: number; after?: number }): Promise<Row[]>; findSync(coll: string, where?: Where, opts?: { limit?: number; after?: number }): Row[];
  findAll(coll: string, where?: Where, batch?: number): Promise<Row[]>; findAllSync(coll: string, where?: Where, batch?: number): Row[];
  nearest(coll: string, vector: number[], opts?: { k?: number; path?: string; where?: Where }): Promise<Hit[]>; nearestSync(coll: string, vector: number[], opts?: { k?: number; path?: string; where?: Where }): Hit[];
  index(coll: string, path: string): Promise<void>; indexSync(coll: string, path: string): void;
  vectorIndex(coll: string, path?: string): Promise<void>; vectorIndexSync(coll: string, path?: string): void;
  textIndex(coll: string, path?: string): Promise<void>; textIndexSync(coll: string, path?: string): void;
  embed(text: string): Promise<number[]>; embed(texts: string[]): Promise<number[][]>; embedSync(text: string): number[]; embedSync(texts: string[]): number[][];
  search(coll: string, query: string, opts?: SearchOptions): Promise<Hit[]>; searchSync(coll: string, query: string, opts?: SearchOptions): Hit[];
  history(coll: string, id: number): Promise<{ seq: number; doc: Doc | null }[]>; historySync(coll: string, id: number): { seq: number; doc: Doc | null }[];
  asOf(coll: string, id: number, seq: number): Promise<Doc | null>; asOfSync(coll: string, id: number, seq: number): Doc | null;
  collections(): Promise<{ name: string; count: number; indexes: string[] }[]>; collectionsSync(): { name: string; count: number; indexes: string[] }[];
  stats(): Promise<Record<string, unknown>>; statsSync(): Record<string, unknown>;
  compact(): Promise<void>; compactSync(): void;
  batch(writes: Write[]): Promise<(number | null)[]>; batchSync(writes: Write[]): (number | null)[];
  transaction(fn: (tx: Tx) => void): Promise<(number | null)[]>; transactionSync(fn: (tx: Tx) => void): (number | null)[];
  remember(text: string, opts?: { embedding?: number[]; coll?: string; [meta: string]: unknown }): Promise<number>; rememberSync(text: string, opts?: { embedding?: number[]; coll?: string; [meta: string]: unknown }): number;
  recall(query: string | number[], opts?: { k?: number; coll?: string; where?: Where; embedding?: number[]; minScore?: number }): Promise<(Doc & { id: number; score: number })[]>;
  recallSync(query: string | number[], opts?: { k?: number; coll?: string; where?: Where; embedding?: number[]; minScore?: number }): (Doc & { id: number; score: number })[];
  logStep(episode: string, step: number, observation: unknown, action: unknown, reward?: number, opts?: { coll?: string; [extra: string]: unknown }): Promise<number>;
  exportJsonl(coll: string, outPath: string, where?: Where): Promise<number>;
  close(): void;
}

export function open(dir: string, opts?: { durable?: boolean }): Strata;
export function filters(where?: Where): { path: string; op: string; value: unknown }[];
