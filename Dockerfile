FROM rust:1.89.0-slim-bookworm AS build

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential cmake \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY . .
RUN cargo build --locked --release --package meshharbor --bin meshharbor \
    && find runtimes \( -path '*/licenses/*' -o -name README.md \) -type f -print0 \
        | tar --create --null --files-from=- | tar --extract --one-top-level=/runtime-notices

FROM debian:bookworm-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libstdc++6 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 meshharbor \
    && useradd --uid 10001 --gid meshharbor --create-home meshharbor \
    && install -d -m 0700 -o meshharbor -g meshharbor /data

COPY --from=build /src/target/release/meshharbor /usr/local/bin/meshharbor
COPY --from=build /src/LICENSE /src/THIRD-PARTY-NOTICES.md /usr/share/doc/meshharbor/
COPY --from=build /src/docs/licenses/meshharbor-mit.txt /usr/share/doc/meshharbor/docs/licenses/
COPY --from=build /src/apps/studio/THIRD-PARTY-NOTICES.md /src/apps/studio/THIRD-PARTY-LICENSES.txt /usr/share/doc/meshharbor/apps/studio/
COPY --from=build /src/crates/core/models/u2netp/README.md /src/crates/core/models/u2netp/LICENSE /src/crates/core/models/u2netp/LICENSE-rembg /usr/share/doc/meshharbor/crates/core/models/u2netp/
COPY --from=build /src/crates/quadriflow-sys/THIRD_PARTY_NOTICES.md /usr/share/doc/meshharbor/crates/quadriflow-sys/
COPY --from=build /src/crates/quadriflow-sys/src/BOOST-LICENSE_1_0.txt /usr/share/doc/meshharbor/crates/quadriflow-sys/src/
COPY --from=build /src/crates/quadriflow-sys/vendor/eigen/COPYING.* /usr/share/doc/meshharbor/crates/quadriflow-sys/vendor/eigen/
COPY --from=build /src/crates/quadriflow-sys/vendor/lemon/LICENSE /usr/share/doc/meshharbor/crates/quadriflow-sys/vendor/lemon/
COPY --from=build /src/crates/quadriflow-sys/vendor/pcg32/LICENSE /usr/share/doc/meshharbor/crates/quadriflow-sys/vendor/pcg32/
COPY --from=build /src/crates/quadriflow-sys/vendor/quadriflow/LICENSE.txt /usr/share/doc/meshharbor/crates/quadriflow-sys/vendor/quadriflow/
COPY --from=build /runtime-notices/ /usr/share/doc/meshharbor/

ENV MESHHARBOR_HOME=/data
USER meshharbor:meshharbor
ENTRYPOINT ["/usr/local/bin/meshharbor"]
CMD ["serve", "--listen", "127.0.0.1:7432"]
