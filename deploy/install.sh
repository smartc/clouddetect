#!/bin/sh
# Install CloudDetect as a systemd service behind an Apache HTTPS proxy.
#
#   sudo sh deploy/install.sh <hostname> <cert-dir>
#
#   hostname  public name for the site, e.g. clouddetect.example.com
#   cert-dir  directory holding fullchain.pem / privkey.pem,
#             e.g. /etc/letsencrypt/live/example.com
#
# The service runs as the user who invoked sudo, from this checkout.
set -e
if [ $# -ne 2 ]; then
    sed -n '3,9p' "$0" | sed 's/^# \{0,1\}//'
    exit 1
fi
HOSTNAME_ARG=$1
CERT_DIR=$2
cd "$(dirname "$0")"
APP_DIR=$(cd .. && pwd)
RUN_USER=${SUDO_USER:-$(id -un)}

[ -x "$APP_DIR/.venv/bin/python" ] || { echo "No $APP_DIR/.venv: create it first (see README)"; exit 1; }
[ -f "$APP_DIR/config.json" ] || sudo -u "$RUN_USER" cp "$APP_DIR/config.example.json" "$APP_DIR/config.json"

# Stop any manually started instance so the service can bind its ports.
pkill -f "python -m clouddetect run" || true
sleep 1

sed -e "s#@USER@#$RUN_USER#g" -e "s#@DIR@#$APP_DIR#g" clouddetect.service \
    > /etc/systemd/system/clouddetect.service
systemctl daemon-reload
systemctl enable --now clouddetect
systemctl restart clouddetect

a2enmod -q proxy proxy_http headers ssl
sed -e "s#@HOSTNAME@#$HOSTNAME_ARG#g" -e "s#@CERT_DIR@#$CERT_DIR#g" apache-clouddetect.conf \
    > /etc/apache2/sites-available/clouddetect.conf
a2ensite -q clouddetect
apache2ctl configtest
systemctl reload apache2

sleep 4
systemctl --no-pager --lines=5 status clouddetect
echo
curl -s -o /dev/null -w "local   http://127.0.0.1:8091/    -> %{http_code}\n" http://127.0.0.1:8091/
curl -s -o /dev/null -w "alpaca  http://127.0.0.1:11112/   -> %{http_code} (management/apiversions)\n" http://127.0.0.1:11112/management/apiversions
curl -s -o /dev/null -w "proxy   https://$HOSTNAME_ARG/ -> %{http_code}\n" --resolve "$HOSTNAME_ARG:443:127.0.0.1" "https://$HOSTNAME_ARG/"
