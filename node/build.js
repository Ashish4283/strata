// Build the Rust engine and copy it here as strata.node (the file Node loads).
const { execFileSync } = require('child_process');
const fs = require('fs');
const path = require('path');
execFileSync('cargo', ['build', '--release', '--manifest-path', path.join(__dirname, '..', 'Cargo.toml')], { stdio: 'inherit' });
const lib = { win32: 'strata.dll', darwin: 'libstrata.dylib' }[process.platform] || 'libstrata.so';
fs.copyFileSync(path.join(__dirname, '..', 'target', 'release', lib), path.join(__dirname, 'strata.node'));
console.log('built strata.node');
