# The public page, served on its own. Build from the repository root:
#   docker build -f ui/Dockerfile -t cage-fusion-ui .
#
# The model service builds from the root Dockerfile and is not published; this container
# proxies the page's three API routes to it (see ui/nginx.conf).
FROM nginx:1.29-alpine

COPY ui/nginx.conf /etc/nginx/conf.d/default.conf
COPY cage_fusion/api/static/index.html /usr/share/nginx/html/index.html

# The FastAPI service fills this placeholder in at request time; here it is fixed at build
# time, because nginx serves the file as it is.
RUN sed -i 's|__API_BASE__|/cage-fusion-api|' /usr/share/nginx/html/index.html \
 && grep -q '__API_BASE__' /usr/share/nginx/html/index.html && exit 1 || true

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
  CMD wget -qO- http://127.0.0.1:8080/health || exit 1
