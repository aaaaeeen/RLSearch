# Frontend

React UI for RLSearch. The homepage opens the same three stages as the system:

```text
Prepare Data  →  Training  →  Inference
```

Prepare Data uploads tables, performs attribute transformation, selects Core attributes, and builds the enriched entity pool. Training configures nominal filters, up to three supplementary dimensions, and algorithm parameters, then trains EA and AA separately. Inference supports pairwise comparisons and displays entity descriptions, preference explanations, the I-Tree, and final recommendations.

The UI expects the backend on `ws://localhost:8000` and `http://127.0.0.1:8001`.

## Run

Requires Node 18 and Yarn. Start the backend first.

```sh
cd Code/Front/react-app
yarn install
yarn start
```

Open **http://localhost:3000**.

`yarn start` goes through `scripts/run-react-scripts.js`, which adds `--openssl-legacy-provider`. That flag is required because `react-scripts` 2.x does not run on Node 17+ otherwise.

If port 3000 is already in use, stop the previous `yarn start` process first.

| UI | Backend |
|----|---------|
| Prepare Data, task drawer | `http://127.0.0.1:8001` |
| Training, Inference | `ws://localhost:8000` |
