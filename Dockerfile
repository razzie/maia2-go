FROM golang:1.26-alpine AS build
WORKDIR /src
COPY go.mod go.sum ./
RUN go mod download
COPY . .
RUN CGO_ENABLED=0 go test ./... && CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" -o /maia2 ./cmd/maia2

FROM scratch
COPY --from=build /etc/ssl/certs/ca-certificates.crt /etc/ssl/certs/ca-certificates.crt
COPY --from=build /maia2 /maia2
COPY THIRD_PARTY_NOTICES /THIRD_PARTY_NOTICES
WORKDIR /app
USER 65532:65532
EXPOSE 8080
ENTRYPOINT ["/maia2"]
CMD ["serve", "-model", "/models/rapid_model.pt"]
