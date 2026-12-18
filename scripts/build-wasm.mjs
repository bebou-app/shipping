// Compiles the Rust engine (sim/) to WebAssembly into public/wasm/.
// Prerequisites: rustup target add wasm32-unknown-unknown && cargo install wasm-pack
// The site needs it: there is no other engine.
import { execSync } from 'node:child_process';
import { existsSync, rmSync } from 'node:fs';

// Homebrew installs rustup without putting cargo on the PATH
const rustup = '/opt/homebrew/opt/rustup/bin';
const env = { ...process.env };
if (existsSync(rustup) && !env.PATH?.split(':').includes(rustup)) env.PATH = `${rustup}:${env.PATH ?? ''}`;

const has = (cmd) => { try { execSync(`${cmd} --version`, { stdio: 'ignore', env }); return true; } catch { return false; } };
const built = existsSync('public/wasm/shipping_sim_bg.wasm');

if (!has('wasm-pack') || !has('cargo')) {
  console.warn(`\n⚠  ${has('cargo') ? 'wasm-pack' : 'cargo'} not found: ${built ? 'keeping the existing public/wasm/' : 'the 3D simulation will not run'}.`);
  console.warn('   Install: rustup target add wasm32-unknown-unknown && cargo install wasm-pack\n');
  process.exit(process.env.CI ? 1 : 0);
}

execSync('wasm-pack build sim --target web --release --out-dir ../public/wasm --out-name shipping_sim --no-pack', {
  stdio: 'inherit',
  env: { ...env, RUSTFLAGS: `${env.RUSTFLAGS ?? ''} -C target-feature=+simd128`.trim() },
});
for (const f of ['.gitignore', 'package.json', 'README.md']) {
  const p = `public/wasm/${f}`;
  if (existsSync(p)) rmSync(p);
}
console.log('✓ WebAssembly engine ready in public/wasm/');
