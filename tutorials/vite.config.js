import { readFileSync } from 'node:fs';
import react from '@vitejs/plugin-react';
import { defineConfig } from 'vite';
import { viteSingleFile } from 'vite-plugin-singlefile';
import { parse } from 'yaml';

const repository = new URL('../', import.meta.url);
const read = (name) => readFileSync(new URL(name, repository), 'utf8');

// Pliki content/*.yml jako moduły JS.
const yaml = {
  name: 'yaml',
  transform(source, id) {
    if (id.endsWith('.yml')) return { code: `export default ${JSON.stringify(parse(source))}`, map: null };
  },
};

// Jeden plik docs/index.html bez zasobów zewnętrznych: otwiera się z dysku, bez serwera.
export default defineConfig({
  base: './',
  plugins: [yaml, react(), viteSingleFile()],
  define: {
    __GEM_VERSION__: JSON.stringify(read('rbtorch_ai.gemspec').match(/spec\.version = '(.+?)'/)[1]),
    __LIBTORCH_VERSION__: JSON.stringify(read('LIBTORCH_VERSION').trim()),
  },
  build: { outDir: '../docs', emptyOutDir: true },
});
