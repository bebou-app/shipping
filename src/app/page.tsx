import { ShippingCalculator } from '@/components/ShippingCalculator';

export default function Home() {
  return (
    <div className="wrap">
      <header className="top">
        <div className="top-brand">
          <img src="/favicon.svg" alt="" width={40} height={40} />
          <div>
            <h1>Mailer bag</h1>
            <p>The smallest poly mailer that closes around your box.</p>
          </div>
        </div>
        <nav className="top-links" aria-label="Links">
          <a className="author-link" href="https://bebou.app">
            bebou.app
          </a>
          <a
            className="author-link"
            href="https://x.com/pierre_paci"
            target="_blank"
            rel="noopener noreferrer"
          >
            @pierre_paci
          </a>
        </nav>
      </header>
      <ShippingCalculator />
    </div>
  );
}
