/// <reference types="vite/client" />

interface ImportMetaEnv {
  readonly VITE_MLFLOW_PUBLIC_URL?: string;
  readonly VITE_API_URL?: string;
  readonly VITE_GATEWAY_URL?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}

interface Window {
  __APP_CONFIG__?: { apiUrl?: string; mlflowPublicUrl?: string; gatewayUrl?: string };
}
