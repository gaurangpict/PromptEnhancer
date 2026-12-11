-- Online shop database (PostgreSQL 16)
-- Generated schema dump; comments describe each table.

CREATE EXTENSION IF NOT EXISTS citext;

-- People who can log in to the admin panel.
CREATE TABLE staff_users (
    staff_id        SERIAL PRIMARY KEY,
    email           CITEXT NOT NULL UNIQUE,
    full_name       TEXT NOT NULL,
    role            TEXT NOT NULL CHECK (role IN ('admin', 'support', 'warehouse')),
    is_active       BOOLEAN NOT NULL DEFAULT TRUE,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Shoppers. A customer may have many addresses and many orders.
CREATE TABLE customers (
    customer_id     SERIAL PRIMARY KEY,
    email           CITEXT NOT NULL UNIQUE,
    first_name      TEXT NOT NULL,
    last_name       TEXT NOT NULL,
    phone           TEXT,
    marketing_opt_in BOOLEAN NOT NULL DEFAULT FALSE,
    loyalty_tier    TEXT NOT NULL DEFAULT 'bronze' CHECK (loyalty_tier IN ('bronze', 'silver', 'gold')),
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    deleted_at      TIMESTAMPTZ          -- soft delete: NULL means active
);

CREATE TABLE customer_addresses (
    address_id      SERIAL PRIMARY KEY,
    customer_id     INT NOT NULL REFERENCES customers(customer_id),
    label           TEXT NOT NULL DEFAULT 'home',
    line1           TEXT NOT NULL,
    line2           TEXT,
    city            TEXT NOT NULL,
    postal_code     TEXT NOT NULL,
    country_code    CHAR(2) NOT NULL,
    is_default      BOOLEAN NOT NULL DEFAULT FALSE
);

-- Product catalogue.
CREATE TABLE categories (
    category_id     SERIAL PRIMARY KEY,
    parent_id       INT REFERENCES categories(category_id),
    name            TEXT NOT NULL,
    slug            TEXT NOT NULL UNIQUE
);

CREATE TABLE suppliers (
    supplier_id     SERIAL PRIMARY KEY,
    name            TEXT NOT NULL,
    contact_email   CITEXT,
    country_code    CHAR(2) NOT NULL,
    lead_time_days  INT NOT NULL DEFAULT 14
);

CREATE TABLE products (
    product_id      SERIAL PRIMARY KEY,
    sku             TEXT NOT NULL UNIQUE,
    name            TEXT NOT NULL,
    description     TEXT,
    category_id     INT NOT NULL REFERENCES categories(category_id),
    supplier_id     INT REFERENCES suppliers(supplier_id),
    price_cents     INT NOT NULL CHECK (price_cents >= 0),
    currency        CHAR(3) NOT NULL DEFAULT 'EUR',
    is_published    BOOLEAN NOT NULL DEFAULT FALSE,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE product_images (
    image_id        SERIAL PRIMARY KEY,
    product_id      INT NOT NULL REFERENCES products(product_id),
    url             TEXT NOT NULL,
    alt_text        TEXT,
    position        INT NOT NULL DEFAULT 0
);

CREATE TABLE inventory (
    product_id      INT PRIMARY KEY REFERENCES products(product_id),
    warehouse_code  TEXT NOT NULL,
    quantity        INT NOT NULL DEFAULT 0,
    reorder_level   INT NOT NULL DEFAULT 10,
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Orders. Only orders with status 'paid', 'shipped' or 'delivered' count as revenue;
-- 'cancelled' and 'refunded' orders must be excluded from sales figures.
CREATE TABLE orders (
    order_id        SERIAL PRIMARY KEY,
    customer_id     INT NOT NULL REFERENCES customers(customer_id),
    status          TEXT NOT NULL CHECK (status IN ('pending', 'paid', 'shipped', 'delivered', 'cancelled', 'refunded')),
    placed_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    shipping_address_id INT REFERENCES customer_addresses(address_id),
    coupon_code     TEXT,
    shipping_cents  INT NOT NULL DEFAULT 0,
    currency        CHAR(3) NOT NULL DEFAULT 'EUR'
);

-- One row per product in an order. Line total = quantity * unit_price_cents - discount_cents.
CREATE TABLE order_items (
    order_item_id   SERIAL PRIMARY KEY,
    order_id        INT NOT NULL REFERENCES orders(order_id),
    product_id      INT NOT NULL REFERENCES products(product_id),
    quantity        INT NOT NULL CHECK (quantity > 0),
    unit_price_cents INT NOT NULL,
    discount_cents  INT NOT NULL DEFAULT 0
);

CREATE TABLE payments (
    payment_id      SERIAL PRIMARY KEY,
    order_id        INT NOT NULL REFERENCES orders(order_id),
    provider        TEXT NOT NULL CHECK (provider IN ('card', 'paypal', 'bank_transfer')),
    amount_cents    INT NOT NULL,
    status          TEXT NOT NULL CHECK (status IN ('authorized', 'captured', 'failed', 'refunded')),
    processed_at    TIMESTAMPTZ
);

CREATE TABLE shipments (
    shipment_id     SERIAL PRIMARY KEY,
    order_id        INT NOT NULL REFERENCES orders(order_id),
    carrier         TEXT NOT NULL,
    tracking_number TEXT,
    shipped_at      TIMESTAMPTZ,
    delivered_at    TIMESTAMPTZ
);

CREATE TABLE returns (
    return_id       SERIAL PRIMARY KEY,
    order_item_id   INT NOT NULL REFERENCES order_items(order_item_id),
    reason          TEXT NOT NULL,
    status          TEXT NOT NULL CHECK (status IN ('requested', 'approved', 'rejected', 'received')),
    requested_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Marketing.
CREATE TABLE coupons (
    code            TEXT PRIMARY KEY,
    percent_off     INT CHECK (percent_off BETWEEN 1 AND 90),
    amount_off_cents INT,
    valid_from      DATE NOT NULL,
    valid_until     DATE NOT NULL,
    max_uses        INT
);

CREATE TABLE newsletter_sends (
    send_id         SERIAL PRIMARY KEY,
    subject         TEXT NOT NULL,
    sent_at         TIMESTAMPTZ NOT NULL,
    recipients      INT NOT NULL,
    opens           INT NOT NULL DEFAULT 0,
    clicks          INT NOT NULL DEFAULT 0
);

CREATE TABLE product_reviews (
    review_id       SERIAL PRIMARY KEY,
    product_id      INT NOT NULL REFERENCES products(product_id),
    customer_id     INT NOT NULL REFERENCES customers(customer_id),
    rating          INT NOT NULL CHECK (rating BETWEEN 1 AND 5),
    title           TEXT,
    body            TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE wishlists (
    customer_id     INT NOT NULL REFERENCES customers(customer_id),
    product_id      INT NOT NULL REFERENCES products(product_id),
    added_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (customer_id, product_id)
);

-- Support.
CREATE TABLE support_tickets (
    ticket_id       SERIAL PRIMARY KEY,
    customer_id     INT REFERENCES customers(customer_id),
    order_id        INT REFERENCES orders(order_id),
    assigned_to     INT REFERENCES staff_users(staff_id),
    subject         TEXT NOT NULL,
    status          TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'waiting', 'closed')),
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE audit_log (
    audit_id        BIGSERIAL PRIMARY KEY,
    staff_id        INT REFERENCES staff_users(staff_id),
    action          TEXT NOT NULL,
    entity          TEXT NOT NULL,
    entity_id       TEXT NOT NULL,
    details         JSONB,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX idx_orders_customer ON orders(customer_id);
CREATE INDEX idx_orders_placed_at ON orders(placed_at);
CREATE INDEX idx_order_items_order ON order_items(order_id);
CREATE INDEX idx_order_items_product ON order_items(product_id);
CREATE INDEX idx_reviews_product ON product_reviews(product_id);
