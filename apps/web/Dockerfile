FROM node:22-alpine AS builder

WORKDIR /app

COPY package.json package-lock.json* turbo.json ./
COPY packages/shared ./packages/shared
COPY apps/web ./apps/web

RUN npm install
RUN npm run build --workspace=@vortex/shared
RUN npm run build --workspace=@vortex/web

FROM node:22-alpine AS runner
WORKDIR /app

ENV NODE_ENV=production

COPY --from=builder /app/apps/web/.next/standalone ./ || true
COPY --from=builder /app/apps/web/public ./apps/web/public || true
COPY --from=builder /app/apps/web/.next/static ./apps/web/.next/static || true
COPY --from=builder /app/node_modules ./node_modules
COPY --from=builder /app/apps/web ./apps/web
COPY --from=builder /app/packages ./packages
COPY --from=builder /app/package.json ./package.json

EXPOSE 3000

ENV PORT=3000
ENV HOSTNAME="0.0.0.0"

CMD ["npm", "run", "start", "--workspace=@vortex/web"]
