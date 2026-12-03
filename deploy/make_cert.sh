#!/usr/bin/env bash
# 生成自签名 TLS 证书，供本机 / 内网通过 HTTPS 访问。运行：bash deploy/make_cert.sh
#
# 自签名证书只适合开发和内网：浏览器会提示"不受信任"，需要手动点"继续访问"。
# 真正对外的域名应该换成受信任的证书，例如用 certbot 申请 Let's Encrypt 的免费证书，
# 然后把 deploy/certs/rag.crt 和 rag.key 换成正式证书即可，Nginx 配置不用改。
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p certs
openssl req -x509 -newkey rsa:2048 -nodes -days 365 \
  -keyout certs/rag.key -out certs/rag.crt \
  -subj "/CN=localhost" \
  -addext "subjectAltName=DNS:localhost,IP:127.0.0.1"
echo "已生成 deploy/certs/rag.crt 和 deploy/certs/rag.key（有效期 365 天，CN=localhost）"
echo "私钥不要提交到代码仓库。"
