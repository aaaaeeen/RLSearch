/**
 * Launch react-scripts with OpenSSL legacy provider.
 * react-scripts 2.x uses an old webpack that fails on Node 17+ without this flag.
 */
const { spawn } = require("child_process");
const path = require("path");

const appRoot = path.join(__dirname, "..");
const reactScripts = path.join(
    appRoot,
    "node_modules",
    "react-scripts",
    "bin",
    "react-scripts.js"
);

const extra = process.env.NODE_OPTIONS
    ? process.env.NODE_OPTIONS + " --openssl-legacy-provider"
    : "--openssl-legacy-provider";

const child = spawn(process.execPath, [reactScripts, ...process.argv.slice(2)], {
    cwd: appRoot,
    stdio: "inherit",
    env: Object.assign({}, process.env, { NODE_OPTIONS: extra }),
});

child.on("exit", (code, signal) => {
    if (signal) process.kill(process.pid, signal);
    process.exit(code == null ? 1 : code);
});
