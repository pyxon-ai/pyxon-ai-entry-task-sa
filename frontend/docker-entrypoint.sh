#!/bin/sh
set -e

# Substitute environment variables in nginx config
envsubst '$PORT' < /etc/nginx/conf.d/default.conf.template > /etc/nginx/conf.d/default.conf

# Execute the main command
exec "$@"
